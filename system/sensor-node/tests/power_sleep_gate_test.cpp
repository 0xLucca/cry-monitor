#include <assert.h>
#include <atomic>
#include <stdio.h>
#include <thread>

#include "../prototypes/audio-ml-v3-live-trigger-wifi/power_sleep_gate.h"

static void test_dense_inference_cannot_cancel_quiet_sleep()
{
    // The measured pipeline takes about 160 ms of every 250 ms hop. Every
    // 90 ms idle slot used to end before the 100 ms sleep preparation check.
    for (int idle_start_ms = 160; idle_start_ms < 250; ++idle_start_ms) {
        const int old_check_phase_ms = (idle_start_ms + 100) % 250;
        assert(old_check_phase_ms < 160);

        PowerSleepGate gate;
        assert(gate.try_prepare_sleep());
        for (int elapsed_ms = 0; elapsed_ms <= 120; ++elapsed_ms) {
            if ((idle_start_ms + elapsed_ms) % 250 == 0) {
                assert(!gate.try_start_pipeline());
            }
        }
        assert(!gate.pipeline_is_busy());
        assert(!gate.finish_pipeline());
        assert(!gate.try_start_pipeline());
    }
}

static void test_capture_and_upload_finish_before_sleep()
{
    PowerSleepGate gate;
    assert(gate.try_start_pipeline());
    for (int check = 0; check < 1000; ++check) {
        assert(gate.pipeline_is_busy());
        assert(!gate.try_prepare_sleep());
        assert(!gate.cancel_sleep_preparation());
    }
    assert(gate.finish_pipeline());
    assert(gate.try_prepare_sleep());
}

static void test_new_activity_releases_sleep_reservation()
{
    PowerSleepGate gate;
    assert(gate.try_prepare_sleep());
    assert(!gate.try_start_pipeline());
    assert(gate.cancel_sleep_preparation());
    assert(gate.try_start_pipeline());
    assert(gate.finish_pipeline());
    assert(gate.try_prepare_sleep());
}

static void test_concurrent_owners_never_overlap()
{
    PowerSleepGate gate;
    std::atomic<int> active_owners{0};
    std::atomic<bool> start{false};
    auto worker = [&](bool pipeline) {
        while (!start.load()) {
            std::this_thread::yield();
        }
        for (int iteration = 0; iteration < 50000; ++iteration) {
            const bool acquired = pipeline
                ? gate.try_start_pipeline() : gate.try_prepare_sleep();
            if (!acquired) {
                std::this_thread::yield();
                continue;
            }
            assert(active_owners.fetch_add(1) == 0);
            std::this_thread::yield();
            assert(active_owners.fetch_sub(1) == 1);
            assert(pipeline
                ? gate.finish_pipeline() : gate.cancel_sleep_preparation());
        }
    };
    std::thread inference(worker, true);
    std::thread power(worker, false);
    start.store(true);
    inference.join();
    power.join();
    assert(active_owners.load() == 0);
}

int main()
{
    test_dense_inference_cannot_cancel_quiet_sleep();
    test_capture_and_upload_finish_before_sleep();
    test_new_activity_releases_sleep_reservation();
    test_concurrent_owners_never_overlap();
    puts("PASS: quiet sleep, pending upload, activity cancellation, concurrent ownership");
}
