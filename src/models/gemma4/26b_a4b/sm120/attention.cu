#include "attention.cuh"
#include "kv_storage.cuh"
#include "gewell/compact_global_cache.h"
#include "gewell/mtp_attention.h"
#include <algorithm>
#include <stdexcept>

namespace gewell::gemma4_26b_a4b::sm120 {
namespace {
using B = __nv_bfloat16;
constexpr unsigned Heads = 16;
// Local blocks take one key tile spanning the 1023-key window plus the block,
// so no online rescale is needed. Global blocks are wide so each key tile is
// gathered once per 1024 rows and GEMMs stay large.
template <bool Global> struct Shape {
  static constexpr unsigned D = Global ? 512 : 256, H = Global ? 2 : 8;
  static constexpr unsigned Queries = Global ? 256 : 256, Tile = Global ? 2048 : 1280;
  static constexpr std::size_t Staged = std::size_t(H) * Tile * D, QElements = std::size_t(Heads) * Queries * D,
      Scores = std::size_t(Heads) * Queries * Tile, States = Heads * Queries;
  static constexpr std::size_t Bytes = (2 * Staged + QElements + Scores) * 2 + (Scores + QElements + 2 * States) * 4;
};
constexpr std::size_t Bytes = std::max(Shape<false>::Bytes, Shape<true>::Bytes);
void blas(cublasStatus_t s) {
  if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("26B attention cuBLAS error "+std::to_string(s));
}

// One launch stages a key tile and, on a block's first tile, its head-major
// queries. Each thread moves eight consecutive elements.
template <bool Global>
__global__ void gather(const B* query, B* out_q, unsigned query_begin, unsigned query_count,
                       const B* key, const B* value, const B* norm,
                       kv_cache::DeviceView cache, unsigned base,
                       unsigned begin, unsigned count, unsigned padded, B* out_k, B* out_v) {
  constexpr unsigned D=Shape<Global>::D, H=Shape<Global>::H, Tile=Shape<Global>::Tile, Lanes=D/8;
  const auto i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  const auto kv_work=std::size_t(padded)*H*Lanes;
  if (i>=kv_work) {
    const auto j=i-kv_work;
    if (j>=std::size_t(query_count)*Heads*Lanes) return;
    const unsigned d=j%Lanes*8, head=j/Lanes%Heads, row=j/(Lanes*Heads);
    *reinterpret_cast<uint4*>(out_q+(std::size_t(head)*query_count+row)*D+d)=
        *reinterpret_cast<const uint4*>(query+(std::size_t(query_begin+row)*Heads+head)*D+d);
    return;
  }
  const unsigned d=i%Lanes*8, head=i/Lanes%H, t=i/(Lanes*H), absolute=begin+t;
  uint4 k{},v{};
  // All staged lanes are initialized, including padded tail positions.
  if (t<count) {
    const bool current=absolute>=base;
    const auto source=(std::size_t(current?absolute-base:0)*H+head)*D+d;
    if (current) {
      k=*reinterpret_cast<const uint4*>(key+source);
      v=*reinterpret_cast<const uint4*>(value+source);
    } else if constexpr (Global) {
      const B* record=compact_global_cache::paged_row(cache.page_pool,cache.page_offsets,
          cache.page_tokens,cache.layer_offset_elements,head,absolute,cache.format);
      v=kv_storage::load_eight(record,128+d,640,cache.format,128);
      if (d<64 || (d>=256 && d<320)) k=kv_storage::load_eight(record,d<64?d:d-192,640,cache.format,128);
    } else {
      auto index=std::size_t(head)*1024+absolute%1024;
      k=kv_storage::load_eight(kv_storage::row(cache.key,index,D,cache.format),d,D,cache.format);
      v=kv_storage::load_eight(kv_storage::row(cache.value,index,D,cache.format),d,D,cache.format);
    }
    if constexpr (Global) {
      if (!(d<64 || (d>=256 && d<320))) {
        auto* kp=reinterpret_cast<B*>(&k);
        const auto* vp=reinterpret_cast<const B*>(&v);
        for (unsigned e=0;e<8;++e)
          kp[e]=__float2bfloat16_rn(__bfloat162float(vp[e])*__bfloat162float(norm[d+e]));
      }
    }
  }
  auto destination=(std::size_t(head)*Tile+t)*D+d;
  *reinterpret_cast<uint4*>(out_k+destination)=k;
  *reinterpret_cast<uint4*>(out_v+destination)=v;
}

template <bool Global>
__global__ void update(const float* scores, B* probabilities, float* numerator,
                       float* maxima, float* denominators, unsigned base,
                       unsigned rows, unsigned begin, unsigned count, bool first, bool image) {
  constexpr unsigned D=Shape<Global>::D, Tile=Shape<Global>::Tile, Values=Tile/32;
  unsigned lane=threadIdx.x%32, row=blockIdx.y*8+threadIdx.x/32, head=blockIdx.x;
  if (row>=rows) return;
  auto state=std::size_t(head)*rows+row, offset=state*Tile;
  unsigned absolute=base+row;
  float values[Values], maximum=-INFINITY;
  for (unsigned i=0;i<Values;++i) {
    unsigned t=lane+i*32, k=begin+t;
    bool visible=t<count && (k<=absolute || image) &&
        (Global || k>=absolute || absolute-k<1024);
    values[i]=visible?scores[offset+t]:-INFINITY;
    maximum=fmaxf(maximum,values[i]);
  }
  for (unsigned d=16;d;d/=2) maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,d));
  maximum=__shfl_sync(0xffffffff,maximum,0);
  float previous=first?-INFINITY:maxima[state];
  float next=fmaxf(previous,maximum);
  float scale=maximum==-INFINITY?(first?0.f:1.f):(previous==-INFINITY?0.f:expf(previous-next));
  if (!first && scale!=1.f)
    for (unsigned d=lane;d<D;d+=32) numerator[state*D+d]*=scale;
  float sums[8]={};
  const unsigned padded=(count+7)/8*8;
  for (unsigned i=0;i<Values;++i) {
    B p=__float2bfloat16_rn(values[i]==-INFINITY?0.f:expf(values[i]-next));
    if (lane+i*32<padded) probabilities[offset+lane+i*32]=p;
    sums[i%8]+=__bfloat162float(p);
  }
  for (unsigned d=4;d;d/=2) for (unsigned i=0;i<d;++i) sums[i]+=sums[i+d];
  float sum=sums[0];
  for (unsigned d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
  if (!lane) {
    maxima[state]=next;
    denominators[state]=__fmul_rn(first?0.f:denominators[state],scale)+sum;
  }
}

template <unsigned D>
__global__ void finish(const float* numerator,const float* denominator,B* output,unsigned rows) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=rows*Heads*(D/8)) return;
  const unsigned d=i%(D/8)*8,head=i/(D/8)%Heads,row=i/(D/8*Heads);
  auto state=std::size_t(head)*rows+row;
  const float total=denominator[state];
  const auto* source=reinterpret_cast<const float4*>(numerator+state*D+d);
  const float4 a=source[0],b=source[1];
  const float values[8]={a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
  uint4 packed;
  auto* out=reinterpret_cast<B*>(&packed);
  for (unsigned e=0;e<8;++e) out[e]=__float2bfloat16_rn(values[e]/total);
  *reinterpret_cast<uint4*>(output+(std::size_t(row)*Heads+head)*D+d)=packed;
}

template <bool Global>
void forward(cublasHandle_t handle,const B* query,const B* key,const B* value,const B* norm,
             kv_cache::DeviceView cache,unsigned base,unsigned rows,B* output,void* scratch,cudaStream_t stream,bool image) {
  using S=Shape<Global>;
  constexpr unsigned D=S::D,H=S::H,Repeat=Heads/H,Queries=S::Queries,Tile=S::Tile;
  constexpr auto Staged=S::Staged,QElements=S::QElements,Scores=S::Scores,States=S::States;
  B* staged_k=static_cast<B*>(scratch),*staged_v=staged_k+Staged,*q=staged_v+Staged;
  B* probabilities=q+QElements;
  float* scores=reinterpret_cast<float*>(probabilities+Scores);
  float* numerator=scores+Scores,*maximum=numerator+QElements,*denominator=maximum+States;
  blas(cublasSetStream(handle,stream));
  for (unsigned qb=0;qb<rows;qb+=Queries) {
    unsigned count=std::min(Queries,rows-qb), absolute=base+qb;
    unsigned first_key=Global?0:(absolute>1023?absolute-1023:0);
    const unsigned end = image && !Global ? base + rows : absolute + count;
    for (unsigned begin=first_key;begin<end;begin+=Tile) {
      unsigned keys=std::min(Tile,end-begin), padded=(keys+7)/8*8;
      const unsigned query_count=begin==first_key?count:0;
      const auto work=(std::size_t(padded)*H+std::size_t(query_count)*Heads)*(D/8);
      gather<Global><<<(work+255)/256,256,0,stream>>>(query,q,qb,query_count,key,value,norm,cache,base,
          begin,keys,padded,staged_k,staged_v);
      float alpha=1.f,zero=0.f,beta=begin==first_key?0.f:1.f;
      long long matrices=std::size_t(Repeat)*count*Tile;
      blas(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,padded,Repeat*count,D,
          &alpha,staged_k,CUDA_R_16BF,D,Tile*D,q,CUDA_R_16BF,D,Repeat*count*D,
          &zero,scores,CUDA_R_32F,Tile,matrices,H,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      update<Global><<<dim3(Heads,(count+7)/8),256,0,stream>>>(scores,probabilities,numerator,
          maximum,denominator,absolute,count,begin,keys,begin==first_key,image && !Global);
      blas(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,D,Repeat*count,padded,
          &alpha,staged_v,CUDA_R_16BF,D,Tile*D,probabilities,CUDA_R_16BF,Tile,matrices,
          &beta,numerator,CUDA_R_32F,D,Repeat*count*D,H,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    finish<D><<<(count*Heads*(D/8)+255)/256,256,0,stream>>>(numerator,denominator,output+std::size_t(qb)*Heads*D,count);
  }
}
// Only current Q/K need a layout change: shared FP8 attention consumes
// head-major Q/K, token-major V, and returns token-major output.
__global__ void head_major(const B* input, B* output, unsigned rows, unsigned heads, unsigned width) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(rows) * heads * width) return;
  const auto d = i % width, head = i / width % heads, row = i / (width * heads);
  output[(head * rows + row) * width + d] = input[i];
}
constexpr unsigned PackInputs = 128, PackRows = 1024, FusedRows = 32;
struct Pack {
  const B *query[PackInputs], *key[PackInputs];
  unsigned end[PackInputs];
  unsigned count;
};
// One block per row; each input's Q/K become head-major at its row offset.
template <unsigned D, unsigned KvHeads>
__global__ void head_major_batch(const __grid_constant__ Pack pack, B* q, B* k) {
  unsigned i = 0, high = pack.count - 1;
  while (i < high) {
    const unsigned middle = (i + high) / 2;
    if (blockIdx.x < pack.end[middle]) high = middle;
    else i = middle + 1;
  }
  const unsigned first = i ? pack.end[i - 1] : 0, rows = pack.end[i] - first, row = blockIdx.x - first;
  for (unsigned e = threadIdx.x * 8; e < (Heads + KvHeads) * D; e += blockDim.x * 8) {
    const bool is_q = e < Heads * D;
    const unsigned heads = is_q ? Heads : KvHeads, local = is_q ? e : e - Heads * D;
    const unsigned head = local / D, d = local % D;
    const auto* source = (is_q ? pack.query[i] : pack.key[i]) + (std::size_t(row) * heads + head) * D + d;
    auto* target = (is_q ? q + std::size_t(first) * Heads * D : k + std::size_t(first) * KvHeads * D) +
        (std::size_t(head) * rows + row) * D + d;
    *reinterpret_cast<uint4*>(target) = *reinterpret_cast<const uint4*>(source);
  }
}
void validate(cublasHandle_t handle,const AttentionInput& input,const B* norm,bool global,unsigned max_rows) {
  const auto& cache=input.cache;
  if (!handle || !input.query || !input.key || !input.value || !input.output || input.rows>max_rows ||
      (input.image && input.rows>1120) ||
      std::uint64_t(input.position)+input.rows>262144 || (global && !norm) ||
      (cache.format!=kv_cache::Format::bf16 && cache.format!=kv_cache::Format::fp8))
    throw std::invalid_argument("26B attention: invalid inputs");
  if (input.position && (global ? (!cache.page_pool || !cache.page_offsets || cache.page_tokens!=256 ||
      (std::uint64_t(input.position)+255)/256>cache.page_count) : (!cache.key || !cache.value || cache.capacity!=1024)))
    throw std::invalid_argument("26B attention: missing committed history");
}
}  // namespace

AttentionWorkspace::AttentionWorkspace(unsigned max_rows, attention::Compute local, attention::Compute global)
    : max_rows_(max_rows), local_(local), global_(global) {
  const auto valid = [](auto value) { return value == attention::Compute::bf16 || value == attention::Compute::fp8; };
  if (!max_rows || max_rows > 4096 || !valid(local) || !valid(global))
    throw std::invalid_argument("26B attention: invalid workspace geometry or compute");
  decode_inputs_.reserve(32);
  fused_inputs_.reserve(PackInputs);
  // Shared multi-row kernels keep at most eight rows of split partials per tile.
  const auto shared_bytes = mtp_attention::fp8_scratch_bytes(16, 8, 262144);
  const bool fp8 = local == attention::Compute::fp8 || global == attention::Compute::fp8;
  if (local == attention::Compute::bf16 || global == attention::Compute::bf16)
    storage_ = std::make_unique<cuda_detail::DeviceAllocation>(std::max(Bytes, shared_bytes));
  if (fp8)
    fp8_ = std::make_unique<cuda_detail::DeviceAllocation>(mtp_attention::fp8_scratch_bytes(16, max_rows, 262144));
  const std::size_t packed_rows = fp8 ? max_rows : std::min(max_rows, PackRows);
  packed_ = std::make_unique<cuda_detail::DeviceAllocation>(packed_rows * (16 * 512 + 8 * 256) * sizeof(B));
}
void AttentionWorkspace::run(cublasHandle_t handle,const B* query,const B* key,const B* value,
    const B* norm,kv_cache::DeviceView cache,bool global,unsigned position,unsigned rows,
    B* output,cudaStream_t stream,bool image) {
  if (!rows) return;
  validate(handle,{query,key,value,cache,position,rows,output,image},norm,global,max_rows_);
  if ((global ? global_ : local_) == attention::Compute::fp8) {
    const unsigned width = global ? 512 : 256, kv_heads = global ? 2 : 8;
    auto* q = static_cast<B*>(packed_->data());
    auto* k = q + std::size_t(max_rows_) * 16 * 512;
    head_major<<<(std::size_t(rows) * 16 * width + 255) / 256, 256, 0, stream>>>(query, q, rows, 16, width);
    head_major<<<(std::size_t(rows) * kv_heads * width + 255) / 256, 256, 0, stream>>>(key, k, rows, kv_heads, width);
    cuda_detail::check_cuda(cudaGetLastError(), "26B FP8 attention packing");
    mtp_attention::run_fp8_batch(16, {{q, k, value, cache, position, rows, output, image && !global}}, norm,
        global ? gemma4_31b::AttentionKind::global : gemma4_31b::AttentionKind::local,
        fp8_->data(), fp8_->size(), stream);
    return;
  }
  if (global) forward<true>(handle,query,key,value,norm,cache,position,rows,output,storage_->data(),stream,image);
  else forward<false>(handle,query,key,value,norm,cache,position,rows,output,storage_->data(),stream,image);
  cuda_detail::check_cuda(cudaGetLastError(),"26B attention launch");
}
void AttentionWorkspace::run_batch(cublasHandle_t handle,const std::vector<AttentionInput>& inputs,
    const B* norm,bool global,cudaStream_t stream) {
  for (const auto& input:inputs)
    if (input.rows) validate(handle,input,norm,global,max_rows_);
  const auto compute=global?global_:local_;
  const auto kind=global?gemma4_31b::AttentionKind::global:gemma4_31b::AttentionKind::local;
  const unsigned width=global?512:256,kv_heads=global?2:8;
  const auto capacity=packed_->size()/((16*512+8*256)*sizeof(B));
  auto* packed_q=static_cast<B*>(packed_->data());
  auto* packed_k=packed_q+capacity*16*512;
  auto& decode=decode_inputs_;
  auto& fused=fused_inputs_;
  decode.clear();
  fused.clear();
  Pack pack{};
  unsigned packed_rows=0;
  const auto flush_decode=[&] {
    if (decode.empty()) return;
    mtp_attention::run_decode_batch(16,decode,norm,kind,storage_->data(),storage_->size(),stream);
    decode.clear();
  };
  const auto flush_fused=[&] {
    if (fused.empty()) return;
    pack.count=fused.size();
    if (global) head_major_batch<512,2><<<packed_rows,256,0,stream>>>(pack,packed_q,packed_k);
    else head_major_batch<256,8><<<packed_rows,256,0,stream>>>(pack,packed_q,packed_k);
    cuda_detail::check_cuda(cudaGetLastError(),"26B attention packing");
    if (compute==attention::Compute::fp8)
      mtp_attention::run_fp8_batch(16,fused,norm,kind,fp8_->data(),fp8_->size(),stream);
    else mtp_attention::run_batch(16,fused,norm,kind,storage_->data(),storage_->size(),stream);
    fused.clear();
    packed_rows=0;
  };
  // Inputs are independent and every launch is stream-ordered, so packed and
  // scratch reuse is safe in any grouping.
  for (const auto& input:inputs) {
    if (!input.rows) continue;
    if (input.image || input.rows>FusedRows) {
      run(handle,input.query,input.key,input.value,norm,input.cache,global,input.position,
          input.rows,input.output,stream,input.image);
    } else if (input.rows==1 && compute==attention::Compute::bf16) {
      decode.push_back({input.query,input.key,input.value,input.cache,input.position,1,input.output});
      if (decode.size()==32) flush_decode();
    } else {
      if (fused.size()==PackInputs || packed_rows+input.rows>capacity) flush_fused();
      const auto i=fused.size();
      pack.query[i]=input.query;
      pack.key[i]=input.key;
      fused.push_back({packed_q+std::size_t(packed_rows)*16*width,packed_k+std::size_t(packed_rows)*kv_heads*width,
          input.value,input.cache,input.position,input.rows,input.output});
      pack.end[i]=packed_rows+=input.rows;
    }
  }
  flush_decode();
  flush_fused();
}
}  // namespace gewell::gemma4_26b_a4b::sm120
