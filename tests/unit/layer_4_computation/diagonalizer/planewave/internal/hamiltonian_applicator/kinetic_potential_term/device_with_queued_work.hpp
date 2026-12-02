#pragma once

/**
 * DeviceWithQueuedWork — a host stand-in for a device that still has work
 * queued. For tests of what a device term does with vectors the device has not
 * finished writing.
 */

#include <functional>

#include "utils/gpu_device_backend_cpu_backed.hpp"

namespace q3::test_support {

/**
 * The queued work runs, and is counted, when the device is synchronized, as
 * kernels writing a device run's vectors finish only then.
 */
class DeviceWithQueuedWork : public CPUBackedGPUDeviceBackend {
  public:
    void synchronize() override {
        ++number_of_synchronizations;
        queued_work();
        queued_work = [] {};
    }

    std::function<void()> queued_work = [] {};
    int number_of_synchronizations = 0;
};

} // namespace q3::test_support
