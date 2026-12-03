/**
 * @file PPOKit/include/ppokit/view/replay.hpp
 * @brief Replays: the world frames of played episodes kept in a file, and their playback.
 * @details ppokit-run can record the evaluation episodes it plays (ppokit-run eval --replay):
 * after each step it writes the task's world groups as one frame of ppokit/view/frames.hpp,
 * each group a port named as in task.json. ppokit-viewer plays the file back through a
 * Visualiseur view (ppokit-viewer --replay FILE), with pause, speed and frame-by-frame steps.
 * A view replays what it shows live when its world ports carry the names of the task's world
 * groups; a port a view expects and a replay lacks (rewards, actions) is simply absent.
 *
 * File format (numbers in the byte order of the machine, like the frames):
 *
 * @verbatim
 * "PPKR"  version:u16  reserved:u16
 * per frame: episode:u32  step:u32  size:u32  packed:u32  `packed` bytes
 * @endverbatim
 *
 * The `packed` bytes are the frame (a "PPKV" frame of `size` bytes) with its runs of zero
 * bytes counted instead of written (PackZeroRuns): world rows are mostly zeros, the slots of
 * absent entities, and a replay holds thousands of them.
 *
 * Header-only, no dependency beyond frames.hpp: a tool reads replays without linking anything.
 */
#pragma once

#include "ppokit/view/frames.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::view {

inline constexpr char ReplayMagic[4] = {'P', 'P', 'K', 'R'};
inline constexpr std::uint16_t ReplayVersion = 1;

/**
 * @brief Packs bytes by counting their runs of zeros.
 * @details The packed form is a sequence of `zeros:u32  literal:u32  literal bytes`: `zeros`
 * zero bytes, then `literal` bytes copied as they are. A run shorter than the eight bytes of
 * the two counts stays in the literal bytes.
 * @param packed Receives the packed form; its previous content is dropped.
 */
inline void PackZeroRuns(unsigned char const* data, std::size_t size, std::vector<unsigned char>& packed)
{
    constexpr std::size_t ShortestRun = 2 * sizeof(std::uint32_t) + 1;
    auto const zerosFrom = [&](std::size_t from) {
        std::size_t end = from;
        while (end < size && data[end] == 0)
        {
            ++end;
        }
        return end - from;
    };
    auto const append = [&](std::uint32_t count) {
        unsigned char bytes[sizeof(count)];
        std::memcpy(bytes, &count, sizeof(count));
        packed.insert(packed.end(), bytes, bytes + sizeof(bytes));
    };
    packed.clear();
    std::size_t position = 0;
    while (position < size)
    {
        std::size_t const zeros = zerosFrom(position);
        position += zeros;
        // The literal bytes go on until a run of zeros long enough to be worth counting.
        std::size_t end = position;
        while (end < size)
        {
            std::size_t const run = zerosFrom(end);
            if (run >= ShortestRun || end + run == size)
            {
                break;
            }
            end += run + 1;
        }
        append(static_cast<std::uint32_t>(zeros));
        append(static_cast<std::uint32_t>(end - position));
        packed.insert(packed.end(), data + position, data + end);
        position = end;
    }
}

/**
 * @brief Restores bytes packed by PackZeroRuns.
 * @param bytes Receives exactly `size` bytes.
 * @return False when the packed form does not describe `size` bytes.
 */
inline bool UnpackZeroRuns(unsigned char const* packed, std::size_t packedSize, std::size_t size,
    std::vector<unsigned char>& bytes)
{
    bytes.assign(size, 0);
    std::size_t read = 0;
    std::size_t written = 0;
    while (read < packedSize)
    {
        std::uint32_t zeros = 0;
        std::uint32_t literal = 0;
        if (packedSize - read < sizeof(zeros) + sizeof(literal))
        {
            return false;
        }
        std::memcpy(&zeros, packed + read, sizeof(zeros));
        std::memcpy(&literal, packed + read + sizeof(zeros), sizeof(literal));
        read += sizeof(zeros) + sizeof(literal);
        if (zeros > size - written || literal > size - written - zeros || literal > packedSize - read)
        {
            return false;
        }
        written += zeros;
        std::memcpy(bytes.data() + written, packed + read, literal);
        written += literal;
        read += literal;
    }
    return written == size;
}

/** @brief One group of a world row: its port name, its values per agent and its place in the row. */
struct ReplayGroup final
{
    std::string name;
    std::uint32_t size = 0;
    std::size_t offset = 0;
};

/** @brief Writes the world rows of played steps to a replay file. */
class ReplayWriter final
{
public:
    /**
     * @param file File to write; its folder must exist.
     * @param groups Groups of a world row, in the order of the frames' ports.
     * @param rowSize Values of one agent's world row.
     * @param maximumAgents Largest number of agents of a step.
     * @throws std::runtime_error when the file cannot be created.
     */
    ReplayWriter(std::filesystem::path const& file, std::vector<ReplayGroup> groups, std::size_t rowSize,
        std::uint32_t maximumAgents)
        : groups_(std::move(groups)), rowSize_(rowSize), writer_(PortsOf(groups_), maximumAgents),
          stream_(file, std::ios::binary | std::ios::trunc)
    {
        if (!stream_)
        {
            throw std::runtime_error("cannot create the replay file " + file.string());
        }
        for (ReplayGroup const& group : groups_)
        {
            gathered_.emplace_back(std::size_t{maximumAgents} * group.size);
        }
        pointers_.resize(groups_.size(), nullptr);
        stream_.write(ReplayMagic, sizeof(ReplayMagic));
        WriteValue(ReplayVersion);
        WriteValue(std::uint16_t{0});
    }

    /**
     * @brief Records one step.
     * @param world `agents` rows of rowSize values, as the environment wrote them.
     * @return False when the step has too many agents or the file can no longer be written.
     */
    bool Write(std::uint32_t episode, std::uint32_t step, std::uint32_t agents, float const* world)
    {
        // A frame holds each port's values agent after agent: the rows are regrouped by port.
        for (std::size_t index = 0; index < groups_.size(); ++index)
        {
            ReplayGroup const& group = groups_[index];
            if (std::size_t{agents} * group.size > gathered_[index].size())
            {
                return false;
            }
            for (std::uint32_t agent = 0; agent < agents; ++agent)
            {
                float const* const source = world + std::size_t{agent} * rowSize_ + group.offset;
                std::copy(source, source + group.size, gathered_[index].begin() + std::size_t{agent} * group.size);
            }
            pointers_[index] = gathered_[index].data();
        }
        std::size_t const size = writer_.Write(sequence_++, agents, pointers_.data());
        if (size == 0)
        {
            return false;
        }
        PackZeroRuns(writer_.Data(), size, packed_);
        WriteValue(episode);
        WriteValue(step);
        WriteValue(static_cast<std::uint32_t>(size));
        WriteValue(static_cast<std::uint32_t>(packed_.size()));
        stream_.write(reinterpret_cast<char const*>(packed_.data()), static_cast<std::streamsize>(packed_.size()));
        return static_cast<bool>(stream_);
    }

    /** @brief Frames written so far. */
    std::uint64_t Frames() const noexcept { return sequence_; }

private:
    static std::vector<FramePort> PortsOf(std::vector<ReplayGroup> const& groups)
    {
        std::vector<FramePort> ports;
        for (ReplayGroup const& group : groups)
        {
            ports.push_back({group.name, group.size});
        }
        return ports;
    }

    template<typename Value>
    void WriteValue(Value value)
    {
        stream_.write(reinterpret_cast<char const*>(&value), sizeof(value));
    }

    std::vector<ReplayGroup> groups_;
    std::size_t rowSize_;
    FrameWriter writer_;
    std::ofstream stream_;
    std::vector<std::vector<float>> gathered_;
    std::vector<float const*> pointers_;
    std::vector<unsigned char> packed_;
    std::uint64_t sequence_ = 0;
};

/** @brief One recorded step: where it comes from and its frame, kept packed as in the file. */
struct ReplayFrame final
{
    std::uint32_t episode = 0;
    std::uint32_t step = 0;
    /** @brief Bytes of the frame once unpacked. */
    std::uint32_t size = 0;
    std::vector<unsigned char> packed;

    /** @brief Unpacks the frame as a view receives it; ReadReplay has checked that it unpacks. */
    void Unpack(std::vector<unsigned char>& bytes) const
    {
        (void)UnpackZeroRuns(packed.data(), packed.size(), size, bytes);
    }
};

/**
 * @brief Reads a whole replay file.
 * @throws std::runtime_error when the file is missing, is not a replay of this version, is
 *         cut in the middle of a frame, or holds a frame that does not unpack.
 */
inline std::vector<ReplayFrame> ReadReplay(std::filesystem::path const& file)
{
    std::ifstream stream(file, std::ios::binary);
    if (!stream)
    {
        throw std::runtime_error("cannot open the replay file " + file.string());
    }
    char magic[4] = {};
    std::uint16_t version = 0;
    std::uint16_t reserved = 0;
    stream.read(magic, sizeof(magic));
    stream.read(reinterpret_cast<char*>(&version), sizeof(version));
    stream.read(reinterpret_cast<char*>(&reserved), sizeof(reserved));
    if (!stream || !std::equal(magic, magic + sizeof(magic), ReplayMagic) || version != ReplayVersion)
    {
        throw std::runtime_error(file.string() + " is not a PPOKit replay of version " + std::to_string(ReplayVersion));
    }
    // A frame is one datagram of a live run at most; a larger size means a damaged file.
    constexpr std::uint32_t LargestFrame = 1U << 24;
    std::vector<ReplayFrame> frames;
    std::vector<unsigned char> unpacked;
    for (;;)
    {
        ReplayFrame frame;
        std::uint32_t packedSize = 0;
        stream.read(reinterpret_cast<char*>(&frame.episode), sizeof(frame.episode));
        if (stream.eof() && stream.gcount() == 0)
        {
            break;
        }
        stream.read(reinterpret_cast<char*>(&frame.step), sizeof(frame.step));
        stream.read(reinterpret_cast<char*>(&frame.size), sizeof(frame.size));
        stream.read(reinterpret_cast<char*>(&packedSize), sizeof(packedSize));
        if (!stream || frame.size > LargestFrame || packedSize > LargestFrame)
        {
            throw std::runtime_error(file.string() + ": damaged replay (frame " + std::to_string(frames.size()) + ")");
        }
        frame.packed.resize(packedSize);
        stream.read(reinterpret_cast<char*>(frame.packed.data()), static_cast<std::streamsize>(packedSize));
        if (!stream)
        {
            throw std::runtime_error(file.string() + ": replay cut in frame " + std::to_string(frames.size()));
        }
        if (!UnpackZeroRuns(frame.packed.data(), frame.packed.size(), frame.size, unpacked))
        {
            throw std::runtime_error(file.string() + ": damaged replay (frame " + std::to_string(frames.size()) + ")");
        }
        frames.push_back(std::move(frame));
    }
    return frames;
}

/**
 * @brief Chooses which frame of a replay to show as time passes: play, pause, speed, steps.
 * @details Pure logic, no clock and no window: the viewer gives the time elapsed since its
 * previous call and shows the frame Index() names. Playback stops on the last frame.
 */
class ReplayPlayer final
{
public:
    /**
     * @param frameCount Frames of the replay.
     * @param framesPerSecond Frames shown per second at speed 1 (the rate of the recorded steps).
     * @throws std::invalid_argument for an empty replay or a rate that is not positive.
     */
    ReplayPlayer(std::size_t frameCount, double framesPerSecond) : count_(frameCount), rate_(framesPerSecond)
    {
        if (frameCount == 0 || !(framesPerSecond > 0.0))
        {
            throw std::invalid_argument("a replay needs at least one frame and a positive frame rate");
        }
    }

    /** @brief Advances the playback by `seconds` of real time; does nothing while paused. */
    void Advance(double seconds) noexcept
    {
        if (paused_ || seconds <= 0.0)
        {
            return;
        }
        position_ = std::min(position_ + seconds * rate_ * speed_, static_cast<double>(count_ - 1));
    }

    void TogglePause() noexcept { paused_ = !paused_; }

    /** @brief Pauses and moves by `frames` frames (negative: backwards), within the replay. */
    void Step(long frames) noexcept
    {
        paused_ = true;
        double const moved = static_cast<double>(Index()) + static_cast<double>(frames);
        position_ = std::clamp(moved, 0.0, static_cast<double>(count_ - 1));
    }

    /** @brief Multiplies the speed by `factor`, kept within [1/16, 16]. */
    void ScaleSpeed(double factor) noexcept
    {
        constexpr double Slowest = 1.0 / 16.0;
        constexpr double Fastest = 16.0;
        speed_ = std::clamp(speed_ * factor, Slowest, Fastest);
    }

    /** @brief Goes back to the first frame, playing. */
    void Restart() noexcept
    {
        position_ = 0.0;
        paused_ = false;
    }

    /** @brief Frame to show. */
    std::size_t Index() const noexcept { return static_cast<std::size_t>(position_); }
    std::size_t Count() const noexcept { return count_; }
    bool Paused() const noexcept { return paused_; }
    double Speed() const noexcept { return speed_; }
    bool AtEnd() const noexcept { return Index() + 1 == count_; }

private:
    std::size_t count_;
    double rate_;
    double speed_ = 1.0;
    double position_ = 0.0;
    bool paused_ = false;
};

} // namespace ppokit::view
