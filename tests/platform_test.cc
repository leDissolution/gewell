#include "gewell/platform.h"

#include <array>
#include <chrono>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
namespace platform = gewell::platform;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct TempDir {
  std::filesystem::path path{platform::create_temp_directory("gewell-platform-test-")};
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

void binary_round_trip(const std::filesystem::path& dir) {
  // Token ID 10 (0x0A, '\n') and token ID 26 (0x1A, Ctrl+Z/EOF) must survive
  // create_temp_file, hard_link, open_create_exclusive, pread_fd, read_fd, and
  // map_readonly without MSVC text-mode translation or premature EOF.
  const std::array<std::uint8_t, 8> expected{10, 0, 0, 0, 26, 0, 0, 0};

  std::filesystem::path temp_path;
  const int temp_fd = platform::create_temp_file(dir, ".tokens-", temp_path);
  require(temp_fd >= 0, "create_temp_file failed");
  require(platform::write_fd(temp_fd, expected.data(), expected.size()) == 8,
          "temp file binary write failed");
  require(platform::close_fd(temp_fd) == 0, "temp file close failed");

  const auto published = dir / "published.u32";
  require(platform::hard_link(temp_path, published), "hard_link publish failed");
  require(platform::unlink_file(temp_path) == 0, "unlink temp file failed");
  require(!std::filesystem::exists(temp_path), "temp file still exists after unlink");

  const int ro_fd = platform::open_readonly(published);
  require(ro_fd >= 0, "open_readonly failed");
  platform::FileStat st{};
  require(platform::stat_fd(ro_fd, st) && st.is_regular && st.size == 8,
          "binary file size altered (text mode translation)");

  std::array<std::uint8_t, 8> read_back{};
  require(platform::read_fd(ro_fd, read_back.data(), read_back.size()) == 8,
          "read_fd stopped early on byte 26");
  require(read_back == expected, "read_fd bytes differed");

  std::array<std::uint8_t, 4> second_token{};
  require(platform::pread_fd(ro_fd, second_token.data(), 4, 4) == 4,
          "pread_fd failed on offset 4");
  require(second_token == std::array<std::uint8_t, 4>{26, 0, 0, 0},
          "pread_fd returned wrong bytes");

  void* mapped = platform::map_readonly(ro_fd, 8);
  require(mapped != nullptr, "map_readonly failed");
  require(std::memcmp(mapped, expected.data(), 8) == 0, "mapped bytes differed");
  platform::unmap_readonly(mapped, 8);
  require(platform::close_fd(ro_fd) == 0, "close_fd failed");
}

void file_locking(const std::filesystem::path& dir) {
  const auto path = (dir / "locked.jsonl").string();
  std::FILE* first = std::fopen(path.c_str(), "a+b");
  require(first != nullptr, "open first locked file");
  require(platform::try_lock_exclusive(first), "lock first writer");
  const std::string line1 = "{\"seq\":1}\n";
  require(std::fwrite(line1.data(), 1, line1.size(), first) == line1.size() &&
          std::fflush(first) == 0,
          "write first line");

  // Separate reader must succeed while writer holds the lock.
  {
    std::ifstream reader(path, std::ios::binary);
    std::string line;
    require(bool(std::getline(reader, line)) && line == "{\"seq\":1}",
            "separate reader blocked by exclusive writer lock");
  }

  // Second writer must be rejected while first holds the lock.
  std::FILE* second = std::fopen(path.c_str(), "a+b");
  require(second != nullptr, "open second handle");
  require(!platform::try_lock_exclusive(second), "duplicate writer was not rejected");
  std::fclose(second);

  // Release first writer, reopen, and append without losing prior records.
  std::fclose(first);
  std::FILE* reopened = std::fopen(path.c_str(), "a+b");
  require(reopened != nullptr && platform::try_lock_exclusive(reopened),
          "reopen and lock failed after release");
  const std::string line2 = "{\"seq\":2}\n";
  require(std::fwrite(line2.data(), 1, line2.size(), reopened) == line2.size() &&
          std::fflush(reopened) == 0,
          "append second line failed");
  std::fclose(reopened);

  std::ifstream verify(path, std::ios::binary);
  std::vector<std::string> lines;
  for (std::string l; std::getline(verify, l);) lines.push_back(l);
  require(lines.size() == 2 && lines[0] == "{\"seq\":1}" && lines[1] == "{\"seq\":2}",
          "reopened append lost previous records");
}

void wake_event_drain() {
  platform::WakeEvent wake;
  require(wake.open() && wake.valid(), "WakeEvent open failed");
  for (int i = 0; i < 8; ++i) wake.signal();
  auto entry = platform::make_pollfd(wake.handle(), platform::kPollRead);
  require(platform::poll_sockets(&entry, 1, 100) == 1 &&
          (entry.revents & platform::kPollRead) != 0,
          "WakeEvent did not become readable");
  wake.drain();
  entry = platform::make_pollfd(wake.handle(), platform::kPollRead);
  require(platform::poll_sockets(&entry, 1, 10) == 0,
          "WakeEvent drain left stale wakeups queued");
}

void listener_exclusive_and_reset_recovery() {
  platform::SocketHandle listener = platform::create_tcp_listener_socket();
  require(platform::socket_valid(listener), "create_tcp_listener_socket failed");
  require(platform::configure_listener_reuse(listener), "configure_listener_reuse failed");

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = 0;
  require(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton failed");
  require(::bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0,
          "bind listener failed");
  require(::listen(listener, 16) == 0, "listen failed");

  sockaddr_in bound{};
  socklen_t len = sizeof(bound);
  require(::getsockname(listener, reinterpret_cast<sockaddr*>(&bound), &len) == 0,
          "getsockname failed");
  const std::uint16_t port = ntohs(bound.sin_port);
  require(port != 0, "ephemeral port was 0");

#ifndef _WIN32
  require((::fcntl(listener, F_GETFD) & FD_CLOEXEC) != 0,
          "listener socket lost FD_CLOEXEC");
#endif

  // A second listener on the exact same address/port must fail predictably.
  platform::SocketHandle duplicate = platform::create_tcp_listener_socket();
  require(platform::socket_valid(duplicate), "create duplicate listener failed");
  require(platform::configure_listener_reuse(duplicate), "configure duplicate failed");
  const int dup_bind =
      ::bind(duplicate, reinterpret_cast<sockaddr*>(&bound), sizeof(bound));
  platform::close_socket(duplicate);
  require(dup_bind != 0, "second server unexpectedly bound the same address and port");

  // Connect a client, abort it with SO_LINGER{1,0} (RST) before accept(), then
  // verify a subsequent connection still accepts cleanly.
  auto connect_client = [&]() -> platform::SocketHandle {
    platform::ensure_sockets_initialized();
    platform::SocketHandle c = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    require(platform::socket_valid(c), "create client socket failed");
    require(::connect(c, reinterpret_cast<sockaddr*>(&bound), sizeof(bound)) == 0,
            "connect client failed");
    return c;
  };

  platform::SocketHandle rst_client = connect_client();
  linger abort_linger{1, 0};
  ::setsockopt(rst_client, SOL_SOCKET, SO_LINGER,
               reinterpret_cast<const char*>(&abort_linger), sizeof(abort_linger));
  platform::close_socket(rst_client);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  platform::SocketHandle good_client = connect_client();
  platform::SocketHandle accepted = platform::kInvalidSocket;
  for (int attempt = 0; attempt < 20 && !platform::socket_valid(accepted); ++attempt) {
    auto pfd = platform::make_pollfd(listener, platform::kPollRead);
    if (platform::poll_sockets(&pfd, 1, 50) <= 0) continue;
    for (int k = 0; k < 8; ++k) {
      const auto s = platform::accept_nonblocking(listener);
      if (!platform::socket_valid(s)) {
        if (errno == EINTR || errno == ECONNRESET || errno == ECONNABORTED) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        throw std::runtime_error("unexpected accept error after RST client");
      }
      // Verify whether this accepted socket is the still-open good client.
      const char ping = 'P';
      if (platform::socket_send(good_client, &ping, 1) == 1) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        char got = 0;
        const auto n = platform::socket_recv(s, &got, 1);
        if (n == 1 && got == 'P') {
          accepted = s;
          break;
        }
      }
      platform::close_socket(s);
    }
  }
  require(platform::socket_valid(accepted),
          "healthy connection did not succeed after dropped/RST client");
#ifndef _WIN32
  require((::fcntl(accepted, F_GETFD) & FD_CLOEXEC) != 0,
          "accepted socket lost FD_CLOEXEC");
#endif
  platform::close_socket(accepted);
  platform::close_socket(good_client);
  platform::close_socket(listener);
}

void dummy_handler_a(int) {}
void dummy_handler_b(int) {}

void signal_guard_restore() {
#ifdef _WIN32
  const auto orig_int = std::signal(SIGINT, dummy_handler_a);
  const auto orig_term = std::signal(SIGTERM, dummy_handler_a);
  {
    platform::InterruptSignalGuard guard(dummy_handler_b);
    require(std::signal(SIGINT, dummy_handler_b) == dummy_handler_b,
            "InterruptSignalGuard did not install SIGINT");
  }
  const auto after_int = std::signal(SIGINT, orig_int);
  const auto after_term = std::signal(SIGTERM, orig_term);
  require(after_int == dummy_handler_a && after_term == dummy_handler_a,
          "InterruptSignalGuard did not restore previous Windows signal handlers");
#else
  struct sigaction custom{}, orig_int{}, orig_term{}, orig_pipe{};
  custom.sa_handler = dummy_handler_a;
  sigemptyset(&custom.sa_mask);
  sigaction(SIGINT, &custom, &orig_int);
  sigaction(SIGTERM, &custom, &orig_term);
  sigaction(SIGPIPE, &custom, &orig_pipe);
  {
    platform::InterruptSignalGuard guard(dummy_handler_b);
  }
  struct sigaction after_int{}, after_term{}, after_pipe{};
  sigaction(SIGINT, &orig_int, &after_int);
  sigaction(SIGTERM, &orig_term, &after_term);
  sigaction(SIGPIPE, &orig_pipe, &after_pipe);
  require(after_int.sa_handler == dummy_handler_a &&
          after_term.sa_handler == dummy_handler_a &&
          after_pipe.sa_handler == dummy_handler_a,
          "InterruptSignalGuard did not restore SIGINT/SIGTERM/SIGPIPE handlers");
#endif
}
}  // namespace

int main() {
  try {
    TempDir temp;
    binary_round_trip(temp.path);
    file_locking(temp.path);
    wake_event_drain();
    listener_exclusive_and_reset_recovery();
    signal_guard_restore();
    std::cout << "platform tests passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
