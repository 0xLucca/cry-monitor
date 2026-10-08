#pragma once

#include <atomic>
#include <stdint.h>

// Reserve the quiet transition before yielding to the other CPU core. An
// inference owns this gate through clip capture and upload, so neither path
// can interrupt the other's work after observing an idle pipeline.
class PowerSleepGate {
public:
    bool try_start_pipeline()
    {
        return claim(State::Pipeline);
    }

    bool finish_pipeline()
    {
        return release(State::Pipeline);
    }

    bool try_prepare_sleep()
    {
        return claim(State::PreparingSleep);
    }

    bool cancel_sleep_preparation()
    {
        return release(State::PreparingSleep);
    }

    bool pipeline_is_busy() const
    {
        return state_.load(std::memory_order_acquire) == State::Pipeline;
    }

private:
    enum class State : uint32_t { Idle, Pipeline, PreparingSleep };

    bool claim(State owner)
    {
        State expected = State::Idle;
        return state_.compare_exchange_strong(
            expected, owner, std::memory_order_acq_rel, std::memory_order_acquire);
    }

    bool release(State owner)
    {
        return state_.compare_exchange_strong(
            owner, State::Idle, std::memory_order_release, std::memory_order_relaxed);
    }

    std::atomic<State> state_{State::Idle};
};
