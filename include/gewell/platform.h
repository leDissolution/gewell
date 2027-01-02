#pragma once
// Cross-platform OS primitives for Gewell (POSIX and Windows/MSVC).
// Keep platform headers isolated here and expose typed helpers under
// gewell::platform without polluting the global namespace with POSIX shims.

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>

#else

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

namespace gewell::platform {

inline constexpr int kStdinFd = 0;
inline constexpr int kStdoutFd = 1;
inline constexpr int kStderrFd = 2;

struct FileStat {
  bool is_regular{};
  bool is_fifo{};
  std::int64_t size{};
};

#ifdef _WIN32

using SocketHandle = SOCKET;
inline constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
inline constexpr short kPollRead = POLLRDNORM;
inline constexpr short kPollWrite = POLLWRNORM;
inline constexpr short kPollClientRead = POLLRDNORM;
inline constexpr short kPollErrorMask = POLLERR | POLLNVAL | POLLHUP;

inline bool socket_valid(SocketHandle s) noexcept { return s != INVALID_SOCKET; }

inline int win32_error_to_errno(DWORD err) noexcept {
  switch (err) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
      return ENOENT;
    case ERROR_ACCESS_DENIED:
    case ERROR_SHARING_VIOLATION:
      return EACCES;
    case ERROR_FILE_EXISTS:
    case ERROR_ALREADY_EXISTS:
      return EEXIST;
    case ERROR_INVALID_HANDLE:
      return EBADF;
    case ERROR_INVALID_PARAMETER:
      return EINVAL;
    case ERROR_NOT_ENOUGH_MEMORY:
    case ERROR_OUTOFMEMORY:
      return ENOMEM;
    case ERROR_BROKEN_PIPE:
    case ERROR_NO_DATA:
    case ERROR_PIPE_NOT_CONNECTED:
      return EPIPE;
    case ERROR_LOCK_VIOLATION:
    case ERROR_IO_PENDING:
      return EAGAIN;
    case ERROR_DISK_FULL:
      return ENOSPC;
    default:
      return EIO;
  }
}

inline int wsa_error_to_errno(int err) noexcept {
  switch (err) {
    case WSAEWOULDBLOCK:
      return EAGAIN;
    case WSAEINTR:
      return EINTR;
    case WSAECONNRESET:
      return ECONNRESET;
    case WSAECONNABORTED:
      return ECONNABORTED;
    case WSAEADDRINUSE:
      return EADDRINUSE;
    case WSAENOTSOCK:
      return EBADF;
    case WSAEMFILE:
      return EMFILE;
    case WSAENOBUFS:
      return ENOBUFS;
    case WSAEINVAL:
      return EINVAL;
    default:
      return EIO;
  }
}

inline void ensure_sockets_initialized() {
  static std::once_flag once;
  static int init_error = 0;
  std::call_once(once, [] {
    WSADATA data{};
    init_error = ::WSAStartup(MAKEWORD(2, 2), &data);
  });
  if (init_error != 0) {
    errno = wsa_error_to_errno(init_error);
    throw std::runtime_error("WSAStartup failed with error " + std::to_string(init_error));
  }
}

inline int open_readonly(const std::filesystem::path& path) {
  return ::_wopen(path.c_str(), _O_RDONLY | _O_BINARY);
}

inline int open_create_exclusive(const std::filesystem::path& path, int = 0644,
                                 bool = false) {
  return ::_wopen(path.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY,
                  _S_IREAD | _S_IWRITE);
}

inline int create_temp_file(const std::filesystem::path& directory,
                            std::string_view prefix,
                            std::filesystem::path& created_path) {
  static constexpr char kAlphabet[] = "0123456789abcdefghijklmnopqrstuvwxyz";
  std::random_device rd;
  std::mt19937_64 rng(rd());
  std::uniform_int_distribution<std::size_t> dist(0, sizeof(kAlphabet) - 2);
  for (int attempt = 0; attempt < 256; ++attempt) {
    std::string name(prefix);
    for (int i = 0; i < 8; ++i) name.push_back(kAlphabet[dist(rng)]);
    const auto candidate = directory / name;
    const int fd = ::_wopen(candidate.c_str(),
                            _O_RDWR | _O_CREAT | _O_EXCL | _O_BINARY,
                            _S_IREAD | _S_IWRITE);
    if (fd >= 0) {
      created_path = candidate;
      return fd;
    }
    if (errno != EEXIST) return -1;
  }
  errno = EEXIST;
  return -1;
}

inline std::filesystem::path create_temp_directory(std::string_view prefix) {
  static constexpr char kAlphabet[] = "0123456789abcdefghijklmnopqrstuvwxyz";
  const auto root = std::filesystem::temp_directory_path();
  std::random_device rd;
  std::mt19937_64 rng(rd());
  std::uniform_int_distribution<std::size_t> dist(0, sizeof(kAlphabet) - 2);
  for (int attempt = 0; attempt < 256; ++attempt) {
    std::string name(prefix);
    for (int i = 0; i < 8; ++i) name.push_back(kAlphabet[dist(rng)]);
    const auto candidate = root / name;
    std::error_code ec;
    if (std::filesystem::create_directory(candidate, ec)) return candidate;
    if (ec) throw std::runtime_error("cannot create temporary directory: " + ec.message());
  }
  throw std::runtime_error("cannot create unique temporary directory");
}

inline bool hard_link(const std::filesystem::path& existing_path,
                      const std::filesystem::path& new_path) {
  if (::CreateHardLinkW(new_path.c_str(), existing_path.c_str(), nullptr) != 0)
    return true;
  errno = win32_error_to_errno(::GetLastError());
  return false;
}

inline int unlink_file(const std::filesystem::path& path) {
  return ::_wunlink(path.c_str());
}

inline int close_fd(int fd) { return ::_close(fd); }

inline std::ptrdiff_t read_fd(int fd, void* buffer, std::size_t bytes) {
  constexpr std::size_t kMaxChunk = 1u << 30;
  const unsigned int chunk =
      static_cast<unsigned int>(std::min(bytes, kMaxChunk));
  const int result = ::_read(fd, buffer, chunk);
  return result < 0 ? -1 : static_cast<std::ptrdiff_t>(result);
}

inline std::ptrdiff_t write_fd(int fd, const void* buffer, std::size_t bytes) {
  constexpr std::size_t kMaxChunk = 1u << 30;
  const unsigned int chunk =
      static_cast<unsigned int>(std::min(bytes, kMaxChunk));
  const int result = ::_write(fd, buffer, chunk);
  return result < 0 ? -1 : static_cast<std::ptrdiff_t>(result);
}

inline std::ptrdiff_t pread_fd(int fd, void* buffer, std::size_t bytes,
                               std::int64_t offset) {
  if (::_lseeki64(fd, offset, SEEK_SET) < 0) return -1;
  return read_fd(fd, buffer, bytes);
}

inline bool stat_fd(int fd, FileStat& out) {
  struct _stat64 raw{};
  if (::_fstat64(fd, &raw) != 0) return false;
  out.is_regular = (raw.st_mode & _S_IFMT) == _S_IFREG;
  out.is_fifo = (raw.st_mode & _S_IFMT) == _S_IFIFO;
  out.size = raw.st_size;
  return true;
}

inline bool lstat_path(const std::filesystem::path& path, FileStat& out) {
  struct _stat64 raw{};
  if (::_wstat64(path.c_str(), &raw) != 0) return false;
  out.is_regular = (raw.st_mode & _S_IFMT) == _S_IFREG;
  out.is_fifo = false;
  out.size = raw.st_size;
  return true;
}

inline int file_descriptor(std::FILE* file) { return ::_fileno(file); }

inline bool truncate_file(std::FILE* file, std::int64_t bytes) {
  if (std::fflush(file) != 0) return false;
  const errno_t err = ::_chsize_s(::_fileno(file), bytes);
  if (err != 0) {
    errno = err;
    return false;
  }
  return true;
}

inline bool seek_file_end(std::FILE* file) {
  return ::_fseeki64(file, 0, SEEK_END) == 0;
}

inline void* map_readonly(int fd, std::size_t length) {
  const intptr_t os_handle = ::_get_osfhandle(fd);
  if (os_handle == -1) {
    errno = EBADF;
    return nullptr;
  }
  const HANDLE mapping = ::CreateFileMappingW(
      reinterpret_cast<HANDLE>(os_handle), nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping) {
    errno = win32_error_to_errno(::GetLastError());
    return nullptr;
  }
  void* view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, length);
  const DWORD view_error = view ? ERROR_SUCCESS : ::GetLastError();
  ::CloseHandle(mapping);
  if (!view) errno = win32_error_to_errno(view_error);
  return view;
}

inline void unmap_readonly(void* address, std::size_t) noexcept {
  if (address) ::UnmapViewOfFile(address);
}

inline void advise_sequential(void*, std::size_t) noexcept {}
inline void advise_dontneed(void*, std::size_t) noexcept {}

inline bool try_lock_exclusive(std::FILE* file) {
  const intptr_t os_handle = ::_get_osfhandle(::_fileno(file));
  if (os_handle == -1) {
    errno = EBADF;
    return false;
  }
  // Lock a 1-byte sentinel far beyond EOF. Because Windows LockFileEx is
  // mandatory, locking byte 0 would block separate std::ifstream readers in
  // mtp_file::scan(), whereas locking a fixed sentinel byte beyond EOF gives
  // exclusive writer exclusion across handles/processes while permitting reads
  // of [0, EOF). Closing the handle (or process crash) releases the lock.
  OVERLAPPED overlapped{};
  overlapped.Offset = 0xFFFFFFFEu;
  overlapped.OffsetHigh = 0x7FFFFFFFu;
  if (!::LockFileEx(reinterpret_cast<HANDLE>(os_handle),
                    LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                    0, 1, 0, &overlapped)) {
    errno = win32_error_to_errno(::GetLastError());
    return false;
  }
  return true;
}

inline SocketHandle create_tcp_listener_socket() {
  ensure_sockets_initialized();
  const SOCKET sock = ::WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0,
                                   WSA_FLAG_NO_HANDLE_INHERIT);
  if (sock == INVALID_SOCKET) {
    errno = wsa_error_to_errno(::WSAGetLastError());
    return INVALID_SOCKET;
  }
  u_long nonblocking = 1;
  if (::ioctlsocket(sock, FIONBIO, &nonblocking) != 0) {
    const int err = wsa_error_to_errno(::WSAGetLastError());
    ::closesocket(sock);
    errno = err;
    return INVALID_SOCKET;
  }
  return sock;
}

inline bool configure_listener_reuse(SocketHandle listener) {
  // On Windows, SO_REUSEADDR permits another server to bind the same port
  // simultaneously. SO_EXCLUSIVEADDRUSE ensures a second server fails
  // predictably with WSAEADDRINUSE.
  const DWORD exclusive = 1;
  if (::setsockopt(listener, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
                   reinterpret_cast<const char*>(&exclusive),
                   sizeof(exclusive)) != 0) {
    errno = wsa_error_to_errno(::WSAGetLastError());
    return false;
  }
  return true;
}

inline SocketHandle accept_nonblocking(SocketHandle listener) {
  const SOCKET client = ::accept(listener, nullptr, nullptr);
  if (client == INVALID_SOCKET) {
    errno = wsa_error_to_errno(::WSAGetLastError());
    return INVALID_SOCKET;
  }
  ::SetHandleInformation(reinterpret_cast<HANDLE>(client), HANDLE_FLAG_INHERIT, 0);
  u_long nonblocking = 1;
  if (::ioctlsocket(client, FIONBIO, &nonblocking) != 0) {
    const int err = wsa_error_to_errno(::WSAGetLastError());
    ::closesocket(client);
    errno = err;
    return INVALID_SOCKET;
  }
  return client;
}

inline bool set_socket_int_option(SocketHandle sock, int level, int option,
                                  int value) {
  if (::setsockopt(sock, level, option, reinterpret_cast<const char*>(&value),
                   sizeof(value)) != 0) {
    errno = wsa_error_to_errno(::WSAGetLastError());
    return false;
  }
  return true;
}

inline std::ptrdiff_t socket_recv(SocketHandle sock, void* buffer,
                                  std::size_t bytes) {
  constexpr std::size_t kMaxChunk = 1u << 30;
  const int chunk = static_cast<int>(std::min(bytes, kMaxChunk));
  const int received = ::recv(sock, static_cast<char*>(buffer), chunk, 0);
  if (received == SOCKET_ERROR) {
    errno = wsa_error_to_errno(::WSAGetLastError());
    return -1;
  }
  return static_cast<std::ptrdiff_t>(received);
}

inline std::ptrdiff_t socket_send(SocketHandle sock, const void* buffer,
                                  std::size_t bytes) {
  constexpr std::size_t kMaxChunk = 1u << 30;
  const int chunk = static_cast<int>(std::min(bytes, kMaxChunk));
  const int sent = ::send(sock, static_cast<const char*>(buffer), chunk, 0);
  if (sent == SOCKET_ERROR) {
    errno = wsa_error_to_errno(::WSAGetLastError());
    return -1;
  }
  return static_cast<std::ptrdiff_t>(sent);
}

inline void shutdown_write(SocketHandle sock) noexcept {
  if (socket_valid(sock)) (void)::shutdown(sock, SD_SEND);
}

inline void close_socket(SocketHandle sock) noexcept {
  if (socket_valid(sock)) ::closesocket(sock);
}

inline WSAPOLLFD make_pollfd(SocketHandle sock, short events) noexcept {
  WSAPOLLFD entry{};
  entry.fd = sock;
  entry.events = events;
  entry.revents = 0;
  return entry;
}

inline int poll_sockets(WSAPOLLFD* entries, std::size_t count, int timeout_ms) {
  const int polled = ::WSAPoll(entries, static_cast<ULONG>(count), timeout_ms);
  if (polled == SOCKET_ERROR) {
    errno = wsa_error_to_errno(::WSAGetLastError());
    return -1;
  }
  return polled;
}

class WakeEvent {
 public:
  WakeEvent() = default;
  ~WakeEvent() { close(); }
  WakeEvent(const WakeEvent&) = delete;
  WakeEvent& operator=(const WakeEvent&) = delete;

  bool open() {
    ensure_sockets_initialized();
    const SOCKET sock = ::WSASocketW(AF_INET, SOCK_DGRAM, IPPROTO_UDP, nullptr, 0,
                                     WSA_FLAG_NO_HANDLE_INHERIT);
    if (sock == INVALID_SOCKET) {
      errno = wsa_error_to_errno(::WSAGetLastError());
      return false;
    }
    sockaddr_in bound{};
    bound.sin_family = AF_INET;
    bound.sin_port = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &bound.sin_addr);
    sockaddr_in actual{};
    int actual_length = sizeof(actual);
    u_long nonblocking = 1;
    if (::bind(sock, reinterpret_cast<sockaddr*>(&bound), sizeof(bound)) != 0 ||
        ::getsockname(sock, reinterpret_cast<sockaddr*>(&actual), &actual_length) != 0 ||
        ::connect(sock, reinterpret_cast<sockaddr*>(&actual), actual_length) != 0 ||
        ::ioctlsocket(sock, FIONBIO, &nonblocking) != 0) {
      const int err = wsa_error_to_errno(::WSAGetLastError());
      ::closesocket(sock);
      errno = err;
      return false;
    }
    socket_ = sock;
    return true;
  }

  void close() noexcept {
    if (socket_ != INVALID_SOCKET) {
      ::closesocket(socket_);
      socket_ = INVALID_SOCKET;
    }
  }

  bool valid() const noexcept { return socket_ != INVALID_SOCKET; }
  SocketHandle handle() const noexcept { return socket_; }

  void signal() const noexcept {
    if (socket_ == INVALID_SOCKET) return;
    const char byte = 1;
    (void)::send(socket_, &byte, 1, 0);
  }

  void drain() const noexcept {
    if (socket_ == INVALID_SOCKET) return;
    char buffer[64];
    while (::recv(socket_, buffer, sizeof(buffer), 0) > 0) {}
  }

 private:
  SocketHandle socket_ = INVALID_SOCKET;
};

class InterruptSignalGuard {
 public:
  using Handler = void (*)(int);
  explicit InterruptSignalGuard(Handler handler)
      : previous_int_(std::signal(SIGINT, handler)),
        previous_term_(std::signal(SIGTERM, handler)) {}
  ~InterruptSignalGuard() {
    std::signal(SIGINT, previous_int_);
    std::signal(SIGTERM, previous_term_);
  }
  InterruptSignalGuard(const InterruptSignalGuard&) = delete;
  InterruptSignalGuard& operator=(const InterruptSignalGuard&) = delete;

 private:
  Handler previous_int_;
  Handler previous_term_;
};

inline bool stdin_has_input_or_eof() noexcept {
  const HANDLE handle = ::GetStdHandle(STD_INPUT_HANDLE);
  if (!handle || handle == INVALID_HANDLE_VALUE) return true;
  const DWORD type = ::GetFileType(handle);
  if (type == FILE_TYPE_PIPE) {
    DWORD available = 0;
    if (!::PeekNamedPipe(handle, nullptr, 0, nullptr, &available, nullptr))
      return true;  // Broken pipe / closed write end => EOF ready to read.
    return available > 0;
  }
  if (type == FILE_TYPE_CHAR) {
    DWORD mode = 0;
    if (::GetConsoleMode(handle, &mode))
      return ::WaitForSingleObject(handle, 0) == WAIT_OBJECT_0;
    return true;
  }
  return true;
}

#else

using SocketHandle = int;
inline constexpr SocketHandle kInvalidSocket = -1;
inline constexpr short kPollRead = POLLIN;
inline constexpr short kPollWrite = POLLOUT;
inline constexpr short kPollClientRead = POLLIN | POLLRDHUP;
inline constexpr short kPollErrorMask = POLLERR | POLLNVAL | POLLHUP | POLLRDHUP;

inline bool socket_valid(SocketHandle s) noexcept { return s >= 0; }
inline void ensure_sockets_initialized() noexcept {}

inline int open_readonly(const std::filesystem::path& path) {
  return ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
}

inline int open_create_exclusive(const std::filesystem::path& path,
                                 int mode = 0644, bool nofollow = false) {
  return ::open(path.c_str(),
                O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC |
                    (nofollow ? O_NOFOLLOW : 0),
                mode);
}

inline int create_temp_file(const std::filesystem::path& directory,
                            std::string_view prefix,
                            std::filesystem::path& created_path) {
  std::string pattern = (directory / (std::string(prefix) + "XXXXXX")).string();
  const int fd = ::mkstemp(pattern.data());
  if (fd >= 0) created_path = pattern;
  return fd;
}

inline std::filesystem::path create_temp_directory(std::string_view prefix) {
  std::string pattern =
      (std::filesystem::temp_directory_path() / (std::string(prefix) + "XXXXXX")).string();
  if (!::mkdtemp(pattern.data()))
    throw std::runtime_error("cannot create temporary directory: " +
                             std::string(std::strerror(errno)));
  return pattern;
}

inline bool hard_link(const std::filesystem::path& existing_path,
                      const std::filesystem::path& new_path) {
  return ::link(existing_path.c_str(), new_path.c_str()) == 0;
}

inline int unlink_file(const std::filesystem::path& path) {
  return ::unlink(path.c_str());
}

inline int close_fd(int fd) { return ::close(fd); }

inline std::ptrdiff_t read_fd(int fd, void* buffer, std::size_t bytes) {
  return ::read(fd, buffer, bytes);
}

inline std::ptrdiff_t write_fd(int fd, const void* buffer, std::size_t bytes) {
  return ::write(fd, buffer, bytes);
}

inline std::ptrdiff_t pread_fd(int fd, void* buffer, std::size_t bytes,
                               std::int64_t offset) {
  return ::pread(fd, buffer, bytes, offset);
}

inline bool stat_fd(int fd, FileStat& out) {
  struct stat raw{};
  if (::fstat(fd, &raw) != 0) return false;
  out.is_regular = S_ISREG(raw.st_mode);
  out.is_fifo = S_ISFIFO(raw.st_mode);
  out.size = raw.st_size;
  return true;
}

inline bool lstat_path(const std::filesystem::path& path, FileStat& out) {
  struct stat raw{};
  if (::lstat(path.c_str(), &raw) != 0) return false;
  out.is_regular = S_ISREG(raw.st_mode);
  out.is_fifo = S_ISFIFO(raw.st_mode);
  out.size = raw.st_size;
  return true;
}

inline int file_descriptor(std::FILE* file) { return ::fileno(file); }

inline bool truncate_file(std::FILE* file, std::int64_t bytes) {
  if (std::fflush(file) != 0) return false;
  return ::ftruncate(::fileno(file), bytes) == 0;
}

inline bool seek_file_end(std::FILE* file) {
  return ::fseeko(file, 0, SEEK_END) == 0;
}

inline void* map_readonly(int fd, std::size_t length) {
  void* mapped = ::mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
  return mapped == MAP_FAILED ? nullptr : mapped;
}

inline void unmap_readonly(void* address, std::size_t length) noexcept {
  if (address) ::munmap(address, length);
}

inline void advise_sequential(void* address, std::size_t length) noexcept {
  if (address) ::madvise(address, length, MADV_SEQUENTIAL);
}

inline void advise_dontneed(void* address, std::size_t length) noexcept {
  if (address) ::madvise(address, length, MADV_DONTNEED);
}

inline bool try_lock_exclusive(std::FILE* file) {
  return ::flock(::fileno(file), LOCK_EX | LOCK_NB) == 0;
}

inline SocketHandle create_tcp_listener_socket() {
  return ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
}

inline bool configure_listener_reuse(SocketHandle listener) {
  const int reuse = 1;
  return ::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &reuse,
                      sizeof(reuse)) == 0;
}

inline SocketHandle accept_nonblocking(SocketHandle listener) {
  return ::accept4(listener, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
}

inline bool set_socket_int_option(SocketHandle sock, int level, int option,
                                  int value) {
  return ::setsockopt(sock, level, option, &value, sizeof(value)) == 0;
}

inline std::ptrdiff_t socket_recv(SocketHandle sock, void* buffer,
                                  std::size_t bytes) {
  return ::recv(sock, buffer, bytes, MSG_DONTWAIT);
}

inline std::ptrdiff_t socket_send(SocketHandle sock, const void* buffer,
                                  std::size_t bytes) {
  return ::send(sock, buffer, bytes, MSG_DONTWAIT | MSG_NOSIGNAL);
}

inline void shutdown_write(SocketHandle sock) noexcept {
  if (socket_valid(sock)) (void)::shutdown(sock, SHUT_WR);
}

inline void close_socket(SocketHandle sock) noexcept {
  if (socket_valid(sock)) ::close(sock);
}

inline pollfd make_pollfd(SocketHandle sock, short events) noexcept {
  return pollfd{sock, events, 0};
}

inline int poll_sockets(pollfd* entries, std::size_t count, int timeout_ms) {
  return ::poll(entries, count, timeout_ms);
}

class WakeEvent {
 public:
  WakeEvent() = default;
  ~WakeEvent() { close(); }
  WakeEvent(const WakeEvent&) = delete;
  WakeEvent& operator=(const WakeEvent&) = delete;

  bool open() {
    fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    return fd_ >= 0;
  }

  void close() noexcept {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  bool valid() const noexcept { return fd_ >= 0; }
  SocketHandle handle() const noexcept { return fd_; }

  void signal() const noexcept {
    if (fd_ < 0) return;
    const std::uint64_t one = 1;
    (void)::write(fd_, &one, sizeof(one));
  }

  void drain() const noexcept {
    if (fd_ < 0) return;
    std::uint64_t value = 0;
    (void)::read(fd_, &value, sizeof(value));
  }

 private:
  int fd_ = -1;
};

class InterruptSignalGuard {
 public:
  using Handler = void (*)(int);
  explicit InterruptSignalGuard(Handler handler) {
    struct sigaction action{};
    action.sa_handler = handler;
    sigemptyset(&action.sa_mask);
    sigaction(SIGINT, &action, &previous_int_);
    sigaction(SIGTERM, &action, &previous_term_);
    action.sa_handler = SIG_IGN;
    sigaction(SIGPIPE, &action, &previous_pipe_);
  }
  ~InterruptSignalGuard() {
    sigaction(SIGINT, &previous_int_, nullptr);
    sigaction(SIGTERM, &previous_term_, nullptr);
    sigaction(SIGPIPE, &previous_pipe_, nullptr);
  }
  InterruptSignalGuard(const InterruptSignalGuard&) = delete;
  InterruptSignalGuard& operator=(const InterruptSignalGuard&) = delete;

 private:
  struct sigaction previous_int_{};
  struct sigaction previous_term_{};
  struct sigaction previous_pipe_{};
};

inline bool stdin_has_input_or_eof() noexcept {
  pollfd control{STDIN_FILENO, POLLIN, 0};
  return ::poll(&control, 1, 0) > 0 && (control.revents & (POLLIN | POLLHUP));
}

#endif

}  // namespace gewell::platform
