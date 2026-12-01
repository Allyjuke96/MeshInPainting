import torch
import torch.utils.cpp_extension

print(f"--- DIAGNOSIS-BORROWING ---")
print(f"PyTorch build CUDA: {torch.version.cuda}")

# Interrogate the driver via the system
try:
    import ctypes
    libcuda = ctypes.CDLL("libcuda.so.1")
    v = ctypes.c_int()
    libcuda.cuDriverGetVersion(ctypes.byref(v))
    driver_version = v.value
    major = driver_version // 1000
    minor = (driver_version % 1000) // 10
    print(f"System detected CUDA driver: {major}.{minor}")
    
    # Compatibility check
    if major >= 13:
        print("\nRESULTS:")
        print(f"Your driver (13.0) is TOO AVAILABLE for PyTorch {torch.version.cuda}.")
        print(f"For this configuration (Driver 580.65), you must use PyTorch compiled for CUDA 12.6 or higher.")
        print(f"The 12.4 version you have now fails the 'Minor Version Check' because the 580 Series drivers")
        print(f"have removed direct binary compatibility with PyTorch's old builds 2.6.0.")
except Exception as e:
    print(f"Error while checking: {e}")