
# Update GPU detection and monitoring
import tensorflow as tf

# Add this to your imports
import threading
import logging
import os
import time
import traceback
import psutil
import sys
from logging.handlers import TimedRotatingFileHandler
from datetime import datetime
import gc

# Create a logs directory if it doesn't exist
logs_dir = "./../../../logs"
logs_dir = "/workspace/logs"  # Update to your desired logs directory
os.makedirs(logs_dir, exist_ok=True)

# Configure the main logger
def setup_logger(name, log_file, level=logging.INFO):
    """Set up a logger with file rotation every hour"""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Create a handler that rotates the log file every hour
    handler = TimedRotatingFileHandler(
        os.path.join(logs_dir, log_file),
        when="H",
        interval=1,
        backupCount=72  # Keep logs for 3 days
    )

    # Format with timestamp, logger name, level, and message
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)

    # Add the handler to the logger
    logger.addHandler(handler)

    return logger

# Set up main loggers
main_logger = setup_logger('main_logger', 'main.log')
error_logger = setup_logger('error_logger', 'errors.log', level=logging.ERROR)
resource_logger = setup_logger('resource_logger', 'resources.log')

# Enhance pynvml initialization for A100
# Update GPU monitoring for A100
# Improved GPU detection with better error handling
try:
    import nvidia_smi
    nvidia_smi.nvmlInit()

    # For older systems that might not have nvidia_smi
    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        device_name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(device_name, bytes):
            device_name = device_name.decode()
        main_logger.info(f"Detected GPU: {device_name}")
        if "A100" in device_name:
            main_logger.info("Detected NVIDIA A100 GPU - enabling optimizations for high performance computing")
            # Set more aggressive memory growth strategies for A100
            tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[0], True)
        NVIDIA_SMI_AVAILABLE = True
    except (ImportError, Exception) as e:
        main_logger.info(f"PyNVML initialization failed, trying tensorflow GPU detection")
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            main_logger.info(f"TensorFlow detected {len(gpus)} GPU(s)")
            for gpu in gpus:
                main_logger.info(f"GPU detected: {gpu.name}")
                # Enable memory growth to avoid allocating all memory at once
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                    main_logger.info(f"Memory growth enabled for {gpu.name}")
                except Exception as e:
                    main_logger.warning(f"Failed to set memory growth: {e}")
            NVIDIA_SMI_AVAILABLE = True
        else:
            main_logger.warning("No GPUs detected by TensorFlow")
            NVIDIA_SMI_AVAILABLE = False
except (ImportError, Exception) as e:
    main_logger.warning(f"Failed to initialize NVIDIA tools: {e}")
    NVIDIA_SMI_AVAILABLE = False

# Configure TensorFlow for GPU
if tf.test.is_built_with_cuda():
    main_logger.info("TensorFlow is built with CUDA support")
    # Set more GPU-specific TF configurations
    tf.config.optimizer.set_jit(True)  # Enable XLA JIT compilation
    gpu_options = tf.compat.v1.GPUOptions(allow_growth=True)
    tf.compat.v1.Session(config=tf.compat.v1.ConfigProto(gpu_options=gpu_options))
    main_logger.info("TensorFlow GPU memory growth enabled")
else:
    main_logger.warning("TensorFlow is not built with CUDA support")

# Custom exception hook
def custom_excepthook(exc_type, exc_value, exc_traceback):
    """Log unhandled exceptions with full stack trace"""
    error_msg = ''.join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    error_logger.error(f"Unhandled exception:\n{error_msg}")
    sys.__excepthook__(exc_type, exc_value, exc_traceback)

# Set the custom exception hook
sys.excepthook = custom_excepthook

# Decorator for logging function execution
def log_execution(func):
    """Decorator to log function execution time and status"""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        func_name = func.__name__
        main_logger.info(f"Starting {func_name}")

        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            main_logger.info(f"Completed {func_name} in {execution_time:.2f} seconds")
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            error_logger.error(
                f"Error in {func_name} after {execution_time:.2f} seconds: {str(e)}\n"
                f"Stack trace: {traceback.format_exc()}"
            )
            raise
        finally:
            # Log resources after function execution
            log_system_resources()

    return wrapper


# Memory monitoring thread
def start_memory_monitoring(interval=300):  # Default: 5 minutes
    """Start a thread to monitor memory usage at regular intervals"""
    def monitor_thread():
        while True:
            monitor_memory_usage()
            log_system_resources()
            time.sleep(interval)

    # Start monitoring thread
    thread = threading.Thread(target=monitor_thread, daemon=True)
    thread.start()
    main_logger.info(f"Started memory monitoring thread with interval {interval} seconds")


def log_system_resources():
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    resource_info = {
        "Memory_Usage_MB": f"{memory_info.rss / (1024 * 1024):.2f}",
        "CPU_Usage_Percent": f"{psutil.cpu_percent(interval=None)}",
        "System_Memory_Percent": f"{psutil.virtual_memory().percent}"
    }

    # Improved GPU metrics gathering with better error handling
    if NVIDIA_SMI_AVAILABLE:
        try:
            # Try multiple methods to get GPU info for robustness
            gpu_info_success = False

            # Try pynvml first
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                gpu_util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                power_usage = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
                power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0

                resource_info["GPU_Util_Percent"] = f"{gpu_util.gpu}"
                resource_info["GPU_Memory_Used_MB"] = f"{memory_info.used / (1024 * 1024):.2f}"
                resource_info["GPU_Memory_Total_MB"] = f"{memory_info.total / (1024 * 1024):.2f}"
                resource_info["GPU_Memory_Percent"] = f"{(memory_info.used / memory_info.total) * 100:.2f}"
                resource_info["GPU_Temp_C"] = f"{temp}"
                resource_info["GPU_Power_W"] = f"{power_usage:.2f}/{power_limit:.2f}"

                try:
                    compute_info = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
                    resource_info["GPU_Compute_Processes"] = f"{len(compute_info)}"
                    for proc in compute_info:
                        # Log GPU process info to help debugging
                        proc_name = "Unknown"
                        try:
                            proc_name = psutil.Process(proc.pid).name()
                        except:
                            pass
                        resource_info[f"GPU_Process_{proc.pid}"] = f"{proc_name}: {proc.usedGpuMemory/(1024*1024):.2f} MB"
                except Exception as e:
                    resource_logger.debug(f"Failed to get GPU process info: {e}")

                gpu_info_success = True
            except Exception as e:
                resource_logger.debug(f"Failed to get GPU metrics via pynvml: {e}")

            # Try TensorFlow as fallback
            if not gpu_info_success:
                try:
                    gpus = tf.config.list_physical_devices('GPU')
                    if gpus:
                        for gpu_index, gpu in enumerate(gpus):
                            try:
                                mem_info = tf.config.experimental.get_memory_info(f'GPU:{gpu_index}')
                                resource_info[f"TF_GPU_{gpu_index}_Memory"] = f"{mem_info['current'] / (1024 * 1024):.2f} MB / {mem_info['peak'] / (1024 * 1024):.2f} MB"
                            except:
                                resource_logger.debug(f"Could not get memory info for GPU:{gpu_index}")
                        gpu_info_success = True
                except Exception as e:
                    resource_logger.debug(f"Failed to get GPU metrics via TensorFlow: {e}")

            if not gpu_info_success:
                resource_logger.warning("Failed to get GPU metrics using all available methods")
        except Exception as e:
            resource_logger.warning(f"Failed to get GPU metrics: {e}")

    # Log the collected resource information
    resource_logger.info(", ".join([f"{k}: {v}" for k, v in resource_info.items()]))

# Update monitor_memory_usage function
def monitor_memory_usage():
    """Monitor memory usage of key objects and log potential memory leaks"""
    memory_logger = setup_logger('memory_logger', 'memory_tracking.log')

    try:
        # Get all objects
        import objgraph

        # Log top 20 types
        memory_logger.info("Top 20 types by count:")
        for typename, count in objgraph.most_common_types(20):
            memory_logger.info(f"{typename}: {count}")

        # Log memory usage by process
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        memory_logger.info(f"Process memory: {memory_info.rss / (1024 * 1024):.2f} MB")

        # Get system memory info
        system_memory = psutil.virtual_memory()
        memory_logger.info(f"System memory: {system_memory.percent}% used, {system_memory.available / (1024 * 1024):.2f} MB available")

        # Enhanced GPU memory monitoring with better error handling
        if NVIDIA_SMI_AVAILABLE:
            try:
                # Try multiple methods to get GPU memory info
                try:
                    # Try pynvml first
                    device_count = pynvml.nvmlDeviceGetCount()
                    for i in range(device_count):
                        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                        memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                        memory_logger.info(f"GPU{i} memory: {memory_info.used / (1024 * 1024):.2f} MB used, "
                                          f"{memory_info.free / (1024 * 1024):.2f} MB free, "
                                          f"{memory_info.total / (1024 * 1024):.2f} MB total")

                        # Check for potential memory fragmentation
                        if memory_info.free > 1024 * 1024 * 1024 and memory_info.used / memory_info.total > 0.7:
                            memory_logger.warning(f"Potential GPU memory fragmentation detected on GPU{i}: "
                                                f"{memory_info.free / (1024 * 1024):.2f} MB free but high usage ratio")
                except Exception as e:
                    memory_logger.debug(f"Failed to get GPU memory info via pynvml: {e}")

                # Try TensorFlow as fallback
                gpus = tf.config.list_physical_devices('GPU')
                memory_logger.info(f"TensorFlow devices: {gpus}")
                if gpus:
                    for gpu_id, gpu in enumerate(gpus):
                        try:
                            memory_info = tf.config.experimental.get_memory_info(f'GPU:{gpu_id}')
                            memory_logger.info(f"TF GPU:{gpu_id} memory: {memory_info}")
                        except:
                            memory_logger.info(f"TF GPU:{gpu_id} memory info not available")
            except Exception as e:
                memory_logger.warning(f"Failed to get GPU memory info: {e}")

        # Additional TensorFlow memory inspection
        if hasattr(tf, 'python'):
            if hasattr(tf.python, 'pywrap_tensorflow'):
                if hasattr(tf.python.pywrap_tensorflow, 'EagerTensor'):
                    try:
                        num_tensors = len(tf.python.pywrap_tensorflow.EagerTensor._tensor_map)
                        memory_logger.info(f"Number of live TensorFlow tensors: {num_tensors}")

                        # Recommend cleanup if too many tensors
                        if num_tensors > 10000:
                            memory_logger.warning(f"High number of live tensors ({num_tensors}). Consider calling tf.keras.backend.clear_session() and gc.collect()")
                    except:
                        memory_logger.debug("Could not count live TensorFlow tensors")
    except Exception as e:
        memory_logger.error(f"Error in memory monitoring: {str(e)}\n{traceback.format_exc()}")