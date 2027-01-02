#include "app/offline_io.h"
#include "gewell/platform.h"
#include <array>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace gewell::app::offline;
namespace platform = gewell::platform;

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

struct Temporary {
  std::filesystem::path path{platform::create_temp_directory("gewell-offline-io-")};
  ~Temporary() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};

int open_null_read() {
#ifdef _WIN32
  return ::_open("NUL", _O_RDONLY | _O_BINARY);
#else
  return ::open("/dev/null", O_RDONLY);
#endif
}

int open_null_write() {
#ifdef _WIN32
  return ::_open("NUL", _O_WRONLY | _O_BINARY);
#else
  return ::open("/dev/null", O_WRONLY);
#endif
}

void create_pipe(int fds[2]) {
#ifdef _WIN32
  require(::_pipe(fds, 4096, _O_BINARY) == 0, "cannot create pipe");
#else
  require(::pipe(fds) == 0, "cannot create pipe");
#endif
}

void set_pipe_nonblocking_read(int fd) {
#ifdef _WIN32
  DWORD mode = PIPE_NOWAIT;
  require(::SetNamedPipeHandleState(reinterpret_cast<HANDLE>(::_get_osfhandle(fd)),
                                    &mode, nullptr, nullptr) != 0,
          "cannot make pipe reader nonblocking");
#else
  require(::fcntl(fd, F_SETFL, O_NONBLOCK) == 0, "cannot make pipe reader nonblocking");
#endif
}

std::ptrdiff_t read_pipe_nowait(int fd, char* buffer, std::size_t bytes) {
#ifdef _WIN32
  const HANDLE handle = reinterpret_cast<HANDLE>(::_get_osfhandle(fd));
  DWORD available = 0;
  if (!::PeekNamedPipe(handle, nullptr, 0, nullptr, &available, nullptr) || available == 0)
    return -1;
  DWORD got = 0;
  const DWORD to_read = static_cast<DWORD>(std::min<std::size_t>(bytes, available));
  if (!::ReadFile(handle, buffer, to_read, &got, nullptr)) return -1;
  return static_cast<std::ptrdiff_t>(got);
#else
  return ::read(fd, buffer, bytes);
#endif
}

unsigned long get_pipe_state(int fd) {
#ifdef _WIN32
  DWORD state = 0;
  require(::GetNamedPipeHandleStateA(reinterpret_cast<HANDLE>(::_get_osfhandle(fd)),
                                     &state, nullptr, nullptr, nullptr, nullptr, 0) != 0,
          "cannot inspect pipe mode");
  return state;
#else
  const int flags = ::fcntl(fd, F_GETFL);
  require(flags >= 0, "cannot inspect descriptor flags");
  return static_cast<unsigned long>(flags);
#endif
}

void regular_outputs(const std::filesystem::path& directory) {
  const auto path = (directory / "logits.bf16").string();
  {
    Output output(path, true);
    output.append("abc", 3);
    output.pump();
    require(output.ready(), "regular output did not flush");
    bool rejected = false;
    try { Output duplicate(path, true); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "existing output was overwritten");
    output.complete();
  }
  std::ifstream input(path, std::ios::binary);
  std::string bytes;
  input >> bytes;
  require(bytes == "abc", "regular output bytes changed");

  // Round-trip binary token IDs 10 (0x0A, '\n') and 26 (0x1A, Ctrl+Z/EOF)
  // and verify all eight bytes are preserved verbatim without text-mode translation.
  const auto binary_path = (directory / "tokens_10_26.u32").string();
  const std::array<std::uint8_t, 8> expected_tokens{
      10, 0, 0, 0, 26, 0, 0, 0};
  {
    Output output(binary_path, false);
    output.append(expected_tokens.data(), expected_tokens.size());
    output.pump();
    require(output.ready(), "binary token output did not flush");
    output.complete();
  }
  const int rd = platform::open_readonly(binary_path);
  require(rd >= 0, "cannot reopen binary token output");
  std::array<std::uint8_t, 8> actual_tokens{};
  const auto got = platform::read_fd(rd, actual_tokens.data(), actual_tokens.size());
  std::uint8_t extra = 0;
  const auto eof_check = platform::read_fd(rd, &extra, 1);
  platform::close_fd(rd);
  require(got == 8 && eof_check == 0 && actual_tokens == expected_tokens,
          "binary token IDs 10 and 26 were altered during file I/O");

  const auto failed = (directory / "partial.bf16").string();
  { Output output(failed, false); output.append("partial", 7); output.pump(); }
  require(!std::filesystem::exists(failed), "partial output survived failure");
  { Output output(failed, false); output.complete(); output.discard(); }
  require(!std::filesystem::exists(failed), "multi-output failure preserved an already closed partial result");
}

#ifndef _WIN32
void fifo_backpressure(const std::filesystem::path& directory) {
  const auto path = (directory / "logits.fifo").string();
  require(::mkfifo(path.c_str(), 0600) == 0, "cannot create FIFO");
  Output output(path, true);
  require(!output.ready(), "FIFO opened without a reader");
  const int reader = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
  require(reader >= 0, "cannot open FIFO reader");
  output.pump();
  require(output.ready(), "FIFO did not connect to reader");
  std::vector<std::uint8_t> data(1024 * 1024, 0x5a);
  output.append(data.data(), data.size());
  output.pump();
  require(!output.ready(), "slow reader unexpectedly accepted a full logit chunk");
  // A blocked FIFO must not prevent unrelated local output or cancellation.
  const auto text = (directory / "other.u32").string();
  { Output other(text, false); other.append("ok", 2); other.pump(); other.complete(); }
  output.cancel();
  output.pump();
  require(!output.ready(), "cancelled FIFO was reopened");
  ::close(reader);
  require(std::filesystem::exists(path), "caller-owned FIFO was removed");

  const int disconnected = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
  Output broken(path, true);
  ::close(disconnected);
  broken.append("x", 1);
  broken.pump();
  require(!broken.error().empty(), "disconnected FIFO did not report EPIPE");
}
#endif

void bounded_channel(const std::filesystem::path& directory) {
  const auto input_path = directory / "jobs.jsonl";
  { std::ofstream file(input_path, std::ios::binary); file << "one\ntwo"; }
  const int input = platform::open_readonly(input_path);
  require(input >= 0, "cannot open jobs fixture");
  int pipe[2];
  create_pipe(pipe);
  const auto flags = get_pipe_state(pipe[1]);
  {
    Channel channel(input, pipe[1]);
    require(channel.read_line() == "one" && channel.read_line() == "two" &&
        !channel.read_line() && channel.eof(), "JSONL EOF did not preserve the last line");
    const auto first = channel.event("result");
    require(channel.written_events() < first, "event considered delivered before output");
    channel.pump();
    require(channel.written_events() == first, "event completion was not observed");
    channel.event(std::string(kMaxEventsBytes - 1, 'x'));
    bool rejected = false;
    try { channel.event("overflow"); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected && !channel.ready(), "event queue exceeded its bound");
    channel.pump();
    require(!channel.empty(), "slow event reader did not apply backpressure");
  }
  require(get_pipe_state(pipe[1]) == flags, "descriptor flags were not restored");
  platform::close_fd(input); platform::close_fd(pipe[0]); platform::close_fd(pipe[1]);

  { std::ofstream file(input_path, std::ios::binary); file << std::string(kMaxLineBytes + 1, 'x'); }
  const int too_long = platform::open_readonly(input_path);
  const int sink = open_null_write();
  {
    Channel channel(too_long, sink);
    bool rejected = false;
    try { channel.read_line(); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "oversized JSONL line was accepted");
  }
  platform::close_fd(too_long); platform::close_fd(sink);
}

void resident_open_stdin_pipe() {
  int in_pipe[2], out_pipe[2];
  create_pipe(in_pipe);
  create_pipe(out_pipe);
  set_pipe_nonblocking_read(out_pipe[0]);
  {
    Channel channel(in_pipe[0], out_pipe[1]);
    // With stdin open and idle, read_line must return immediately without blocking.
    require(!channel.read_line() && !channel.eof(),
            "idle open stdin pipe blocked or reported premature EOF");

    const std::string cmd1 = "{\"op\":\"stats\",\"id\":\"job-1\"}\n";
    require(platform::write_fd(in_pipe[1], cmd1.data(), cmd1.size()) ==
            static_cast<std::ptrdiff_t>(cmd1.size()),
            "cannot write first resident command");
    const auto line1 = channel.read_line();
    require(line1.has_value() && *line1 == "{\"op\":\"stats\",\"id\":\"job-1\"}",
            "first resident command was not read");
    // Second poll while stdin remains open must not block so the terminal event
    // can be pumped and observed before the caller sends a second command.
    require(!channel.read_line() && !channel.eof(),
            "subsequent read_line on open stdin pipe blocked or saw EOF");

    const auto seq = channel.event("{\"event\":\"offline_result\",\"id\":\"job-1\"}");
    channel.pump();
    require(channel.empty() && channel.written_events() == seq,
            "resident terminal event did not flush while stdin stayed open");
    char buf[256];
    const auto got = read_pipe_nowait(out_pipe[0], buf, sizeof(buf));
    require(got > 0 && std::string(buf, static_cast<std::size_t>(got)) ==
            "{\"event\":\"offline_result\",\"id\":\"job-1\"}\n",
            "resident terminal event did not arrive before second command");

    const std::string cmd2 = "{\"op\":\"stats\",\"id\":\"job-2\"}\n";
    require(platform::write_fd(in_pipe[1], cmd2.data(), cmd2.size()) ==
            static_cast<std::ptrdiff_t>(cmd2.size()),
            "cannot write second resident command");
    platform::close_fd(in_pipe[1]);
    in_pipe[1] = -1;

    const auto line2 = channel.read_line();
    require(line2.has_value() && *line2 == "{\"op\":\"stats\",\"id\":\"job-2\"}",
            "second resident command was lost");
    require(!channel.read_line() && channel.eof(),
            "closed stdin pipe did not reach EOF");
  }
  platform::close_fd(in_pipe[0]);
  if (in_pipe[1] >= 0) platform::close_fd(in_pipe[1]);
  platform::close_fd(out_pipe[0]);
  platform::close_fd(out_pipe[1]);
}

void batched_events() {
  const int input = open_null_read();
  int pipe[2];
  create_pipe(pipe);
  set_pipe_nonblocking_read(pipe[0]);
  {
    Channel channel(input, pipe[1]);
    std::string expected;
    for (unsigned i = 0; i < 32; ++i) {
      const auto line = "token-" + std::to_string(i);
      expected += line + '\n';
      channel.event(line);
    }
    channel.pump();
    require(channel.empty() && channel.written_events() == 32,
        "one decode batch was not delivered in one poll");
    char buffer[4096];
    const auto count = read_pipe_nowait(pipe[0], buffer, sizeof(buffer));
    require(count == static_cast<std::ptrdiff_t>(expected.size()) &&
        std::string(buffer, static_cast<std::size_t>(count)) == expected,
        "batch event bytes/order changed");

    // Exercise partial writes, an output-full retry, and multiple lines after
    // the partial line. Delivery counters must advance only for full lines.
    const std::string large(256 * 1024, 'x');
    expected = large + "\nafter\n";
    channel.event(large);
    channel.event("after");
    channel.pump();
    require(!channel.empty() && channel.written_events() == 32,
        "partial event was marked delivered");
    channel.pump();  // Full pipe: return promptly without dropping pending bytes.
    require(channel.error().empty(), "ordinary backpressure became an output error");
    std::string actual;
    for (unsigned attempt = 0; attempt < 2048; ++attempt) {
      while (true) {
        const auto n = read_pipe_nowait(pipe[0], buffer, sizeof(buffer));
        if (n <= 0) break;
        actual.append(buffer, static_cast<std::size_t>(n));
      }
      if (channel.empty()) break;
      channel.pump();
    }
    require(channel.empty() && channel.written_events() == 34 && actual == expected,
        "partial batched event flush lost ordering or delivery accounting");
  }
  platform::close_fd(input); platform::close_fd(pipe[0]); platform::close_fd(pipe[1]);

  // A writable regular sink must still yield after a bounded output quantum.
  const int source = open_null_read(), sink = open_null_write();
  {
    Channel channel(source, sink);
    for (unsigned i = 0; i < 128; ++i) channel.event("x");
    channel.pump();
    require(!channel.empty() && channel.written_events() == 64,
        "event pumping did not yield after its write quantum");
    channel.pump();
    require(channel.empty() && channel.written_events() == 128,
        "second event quantum did not finish");
    channel.event(std::string(128 * 1024, 'x'));
    channel.pump();
    require(!channel.empty() && channel.written_events() == 128,
        "event pumping did not yield after its byte quantum");
  }
  platform::close_fd(source); platform::close_fd(sink);
}
}  // namespace

int main() {
  try {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
    Temporary directory;
    regular_outputs(directory.path);
#ifndef _WIN32
    fifo_backpressure(directory.path);
#endif
    bounded_channel(directory.path);
    resident_open_stdin_pipe();
    batched_events();
    std::cout << "offline I/O tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
