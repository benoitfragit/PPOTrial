/** @file session_control_tests.cpp
 * @brief Loopback protocol isolation and retry tests with an independent wire encoder.
 */
#include "ppokit/ipc/control.hpp"
#include "ppokit/live/datagram.hpp"

#include <array>
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace
{
using namespace ppokit;
using namespace std::chrono_literals;
void Check(bool ok, char const *why)
{
    if (!ok)
        throw std::runtime_error(why);
}

/** @brief Poll until the observable protocol event arrives at a bounded deadline. */
template <class Done> void Await(ipc::Supervisor &host, Done done, std::chrono::seconds timeout = 4s)
{
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline)
    {
        host.Tick();
        if (done())
            return;
        std::this_thread::sleep_for(2ms);
    }
    throw std::runtime_error("control event deadline");
}

bool CommandIs(ipc::Supervisor const &host, ipc::Command command, ipc::CommandState state)
{
    auto const result = host.LastCommandResult();
    return result && result->command == command && result->state == state;
}

/** @brief Independent HELLO fixture, in network byte order with sequence 1. */
void CheckWire()
{
    ipc::Supervisor host;
    auto const endpoint = host.Endpoint();
    auto const cut = endpoint.find('/');
    auto const port = static_cast<std::uint16_t>(std::stoul(endpoint.substr(0, cut)));
    live::DatagramSender peer("127.0.0.1", port), other("127.0.0.1", port);
    std::array<unsigned char, 45> bytes{'P', 'P', 'K', 'C', 0, 1, 0, 1};
    for (std::size_t i = 0; i < 16; ++i)
        bytes[8 + i] = static_cast<unsigned char>(std::stoul(endpoint.substr(cut + 1 + 2 * i, 2), nullptr, 16));
    bytes[31] = 1;
    bytes[5] = 2;
    peer.Send(bytes.data(), 44); // Unsupported version.
    bytes[5] = 1;
    bytes[43] = 1;
    peer.Send(bytes.data(), 44); // No payload byte.
    bytes[43] = 0;
    bytes[8] ^= 1;
    peer.Send(bytes.data(), 44); // Different session.
    bytes[8] ^= 1;
    peer.Send(bytes.data(), 17); // Truncated header.
    host.Tick();
    Check(!host.Connected(), "malformed HELLO established a session");
    peer.Send(bytes.data(), 44);
    Await(host, [&] { return host.Connected(); });
    bytes[7] = 4;
    bytes[31] = 3;
    bytes[43] = 1;
    bytes[44] = static_cast<unsigned char>(ipc::State::Paused);
    peer.Send(bytes.data(), 45);
    Await(host, [&] { return host.LastState() == ipc::State::Paused; });
    bytes[44] = static_cast<unsigned char>(ipc::State::Running);
    bytes[31] = 2;
    peer.Send(bytes.data(), 45); // Reordered earlier status.
    bytes[31] = 4;
    other.Send(bytes.data(), 45); // Correct capability, different source port.
    host.Tick();
    Check(host.LastState() == ipc::State::Paused, "stale or wrong-peer status was accepted");
}

void CheckRetries()
{
    ipc::Supervisor host, isolated;
    ipc::Worker worker(host.Endpoint(), true);
    ipc::Worker other(isolated.Endpoint(), false);
    Await(host, [&] { return host.Connected(); });
    Await(isolated, [&] { return isolated.Connected(); });
    Check(host.Request(ipc::Command::Pause), "first request was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Pause, ipc::CommandState::Received); });
    // The learner reaches no simulation boundary for several retry periods, like during a long
    // optimizer update: the pause stays received, and is not confirmed before the run pauses.
    auto const delay = std::chrono::steady_clock::now() + 450ms;
    Await(host, [&] { return std::chrono::steady_clock::now() >= delay; });
    Check(CommandIs(host, ipc::Command::Pause, ipc::CommandState::Received),
          "a pause was confirmed before the run paused");
    // The application ACK is another answer than the receipt: it comes once the run has paused.
    auto paused = std::async(std::launch::async, [&] { return worker.Continue(); });
    Await(host, [&] { return CommandIs(host, ipc::Command::Pause, ipc::CommandState::Applied); });
    host.Request(ipc::Command::Stop);
    Await(host, [&] { return worker.Stopping(); });
    Check(!paused.get(), "a stop did not end the pause");
    Check(!worker.Continue() && other.Continue(), "stop escaped its session");
    Await(host, [&] { return CommandIs(host, ipc::Command::Stop, ipc::CommandState::Applied); });
    Check(!host.Request(ipc::Command::Resume), "resume cleared a latched stop");
    worker.Saving();
    worker.Finish();
}


/**
 * @brief The watched environment: a choice made while the training still loads is kept (its
 *        environments are not counted yet), one beyond them is then refused, and a run that
 *        does not train refuses every choice.
 */
void CheckWatchedEnvironment()
{
    ipc::Supervisor host, player;
    ipc::Worker worker(host.Endpoint(), true);
    ipc::Worker playing(player.Endpoint(), false);
    Await(host, [&] { return host.Connected(); });
    Await(player, [&] { return player.Connected(); });
    Check(host.Observe(5), "first choice was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Observe, ipc::CommandState::Applied); });
    Check(worker.ObservedEnvironment() == 5, "a choice made while the run loads was lost");
    worker.SetObservableEnvironments(4);
    Check(host.Observe(7), "second choice was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Observe, ipc::CommandState::Rejected); });
    Check(worker.ObservedEnvironment() == 5, "an environment the run does not have was watched");
    Check(host.Observe(2), "third choice was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Observe, ipc::CommandState::Applied); });
    Check(worker.ObservedEnvironment() == 2, "an environment the run has was not watched");
    Check(player.Observe(1), "a choice for a run that does not train was not sent");
    Await(player, [&] { return CommandIs(player, ipc::Command::Observe, ipc::CommandState::Rejected); });
    Check(playing.ObservedEnvironment() == 0, "a run that does not train watched a chosen environment");
    worker.Finish();
    playing.Finish();
}

/** @brief A received command has a bounded indeterminate result, then accepts a correlated late answer. */
void CheckIndeterminateAndLateAnswer()
{
    ipc::Supervisor host;
    ipc::Worker worker(host.Endpoint(), true);
    Await(host, [&] { return host.Connected(); });
    Check(host.Request(ipc::Command::Pause), "indeterminate pause was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Pause, ipc::CommandState::Received); });
    // The learner reaches no simulation boundary before the deadline of the command.
    Await(host, [&] { return CommandIs(host, ipc::Command::Pause, ipc::CommandState::Indeterminate); }, 12s);
    Check(host.LastCommandResult()->message.find("not confirmed") != std::string::npos,
        "missing application ACK was not exposed as indeterminate");
    auto paused = std::async(std::launch::async, [&] { return worker.Continue(); });
    Await(host, [&] { return CommandIs(host, ipc::Command::Pause, ipc::CommandState::Applied); });
    Check(host.Request(ipc::Command::Resume), "resume after a late answer was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Resume, ipc::CommandState::Applied); });
    Check(paused.get(), "a resumed run did not continue");
    worker.Finish();
}

/** @brief Pause and Saving survive supervisor silence and reconnect without remaining stuck. */
void CheckReconnectDuringStates()
{
    ipc::Supervisor host;
    ipc::Worker worker(host.Endpoint(), false);
    Await(host, [&] { return host.Connected(); });
    Check(host.Request(ipc::Command::Pause), "pause request was refused");
    Await(host, [&] { return CommandIs(host, ipc::Command::Pause, ipc::CommandState::Received); });
    auto continuation = std::async(std::launch::async, [&] { return worker.Continue(); });
    Await(host, [&] { return host.LastState() == ipc::State::Paused
                            && CommandIs(host, ipc::Command::Pause, ipc::CommandState::Applied); });
    // Without supervisor heartbeats, the worker must release Pause autonomously.
    std::this_thread::sleep_for(3200ms);
    Check(continuation.wait_for(1s) == std::future_status::ready && continuation.get(),
        "lost supervisor left the worker paused indefinitely");
    Await(host, [&] { return host.Connected() && host.LastState() == ipc::State::Running; });
    worker.Saving();
    Await(host, [&] { return host.LastState() == ipc::State::Saving; });
    std::this_thread::sleep_for(3200ms);
    Await(host, [&] { return host.Connected() && host.LastState() == ipc::State::Saving; });
    worker.Finish();
}
void CheckTerminalError()
{
    ipc::Supervisor supervisor;
    {
        ipc::Worker worker(supervisor.Endpoint(), false);
        Await(supervisor, [&] { return supervisor.Connected(); });
        worker.Fail("invalid configuration");
    }
    Await(supervisor, [&] { return supervisor.LastError() == "invalid configuration"; });
}
} // namespace

int main()
{
    try
    {
        CheckWire();
        CheckRetries();
        CheckIndeterminateAndLateAnswer();
        CheckWatchedEnvironment();
        CheckReconnectDuringStates();
        CheckTerminalError();
    }
    catch (std::exception const &error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
