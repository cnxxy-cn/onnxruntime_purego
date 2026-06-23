package ort

import (
	"fmt"
	"unsafe"
)

type Session struct {
	handle      SessionHandle
	engine      *Engine
	InputNames  []string
	OutputNames []string
}

type SessionOptions struct {
	handle SessionOptionsHandle
	engine *Engine
}

func (e *Engine) NewSessionOptions() (*SessionOptions, error) {
	var h SessionOptionsHandle
	status := e.funcs.createSessionOptions(&h)
	if err := e.checkStatus(status); err != nil {
		return nil, err
	}
	return &SessionOptions{handle: h, engine: e}, nil
}

// SetIntraOpNumThreads 设置线程数
func (o *SessionOptions) SetIntraOpNumThreads(num int32) error {
	return o.engine.checkStatus(o.engine.funcs.setIntraOpNumThreads(o.handle, num))
}

// SetCpuMemArena 设置内存池策略
//
//	false: 禁用内存池，推理速度稍慢，但 Destroy 后立即归还内存给 OS ，解决内存滞留问题
//	true: 启用内存池，推理速度最快，但 Destroy 后内存会被缓存以供复用（默认）
func (o *SessionOptions) SetCpuMemArena(useArena bool) error {
	if useArena {
		return o.engine.checkStatus(o.engine.funcs.enableCpuMemArena(o.handle))
	}
	return o.engine.checkStatus(o.engine.funcs.disableCpuMemArena(o.handle))
}

// EnableCUDA 启用 CUDA
func (o *SessionOptions) EnableCUDA() error {
	var cudaOpts CUDAProviderOptionsV2Handle
	status := o.engine.funcs.createCUDAProviderOptions(&cudaOpts)
	if err := o.engine.checkStatus(status); err != nil {
		return fmt.Errorf("failed to create CUDA provider options: %w", err)
	}
	defer o.engine.funcs.releaseCUDAProviderOptions(cudaOpts)

	status = o.engine.funcs.appendExecutionProvider_CUDA_V2(o.handle, cudaOpts)
	return o.engine.checkStatus(status)
}

// OpenVINOOptions OpenVINO Execution Provider 配置
//
// # 字段说明
//
//	DeviceType:  "CPU" / "GPU" / "GPU.0" / "GPU.1" / "AUTO" / "HETERO:GPU,CPU" / "MULTI:GPU,CPU"
//	             默认 "CPU"
//	Precision:   "FP32" / "FP16" / "ACCURACY"
//	             N5105 等 Intel iGPU 跑 FP16 模型时设 "FP16" 收益最大；ACCURACY 表示按模型原始精度
//	NumThreads:  CPU device 时的线程数；GPU 上无意义，留 0 即可
//	NumStreams:  并发推理流数；N5105 这类小核显建议 1，避免 GPU hang
//	CacheDir:    OpenVINO 把 ONNX 编译成 IR + JIT 后会写到这个目录；
//	             下次启动同模型直接复用，能节省十几秒首启时间，强烈建议设置
//	LoadConfig:  额外的 properties JSON 文件路径，留空即可
//	ContextHandle: 传入预先创建的 OpenCL/L0 context (高级用法)，留空即可
//	EnableOpenCLThrottling: 老 iGPU 上能改善多任务调度，N5105 上保持 false
//	EnableQDQOptimizer: INT8 模型可启用，FP16 / FP32 模型置 false
//	DisableDynamicShapes: 输入尺寸完全固定时设 true 可加速首次编译
type OpenVINOOptions struct {
	DeviceType             string
	Precision              string
	NumThreads             int
	NumStreams             int
	CacheDir               string
	LoadConfig             string
	ContextHandle          uintptr
	EnableOpenCLThrottling bool
	EnableQDQOptimizer     bool
	DisableDynamicShapes   bool
}

// EnableOpenVINO 启用 OpenVINO Execution Provider
//
// # 必备前置条件
//
//  1. onnxruntime.so 必须是带 OpenVINO EP 编译的版本
//     （比如从 pip 包 onnxruntime-openvino 抠出来的 libonnxruntime.so.*）
//  2. 同目录下需要有 libonnxruntime_providers_openvino.so / libopenvino*.so / plugins.xml
//  3. 系统上需要安装 Intel compute-runtime（OpenCL ICD + Level Zero backend）
//     N5105 等 Gen11 硬件用 NEO 24.35.x（intel-opencl-icd / intel-level-zero-gpu）
//
// # 典型用法
//
//	opts.EnableOpenVINO(ort.OpenVINOOptions{
//	    DeviceType: "GPU",
//	    Precision:  "FP16",
//	    NumStreams: 1,
//	    CacheDir:   "/var/cache/ov",
//	})
//
// 失败时建议 fallback 到 CPU，不要 fatal——用户机器上没装 Intel 驱动时还能跑。
func (o *SessionOptions) EnableOpenVINO(opts OpenVINOOptions) error {
	if opts.DeviceType == "" {
		opts.DeviceType = "CPU"
	}
	if opts.Precision == "" {
		opts.Precision = "FP16"
	}

	// 用 LinkedHashMap 风格收集 key/value，保证顺序固定方便排查日志
	type kv struct{ k, v string }
	pairs := []kv{
		{"device_type", opts.DeviceType},
		{"precision", opts.Precision},
	}
	if opts.NumThreads > 0 {
		pairs = append(pairs, kv{"num_of_threads", fmt.Sprintf("%d", opts.NumThreads)})
	}
	if opts.NumStreams > 0 {
		pairs = append(pairs, kv{"num_streams", fmt.Sprintf("%d", opts.NumStreams)})
	}
	if opts.CacheDir != "" {
		pairs = append(pairs, kv{"cache_dir", opts.CacheDir})
	}
	if opts.LoadConfig != "" {
		pairs = append(pairs, kv{"load_config", opts.LoadConfig})
	}
	if opts.ContextHandle != 0 {
		pairs = append(pairs, kv{"context", fmt.Sprintf("0x%x", opts.ContextHandle)})
	}
	if opts.EnableOpenCLThrottling {
		pairs = append(pairs, kv{"enable_opencl_throttling", "true"})
	}
	if opts.EnableQDQOptimizer {
		pairs = append(pairs, kv{"enable_qdq_optimizer", "true"})
	}
	if opts.DisableDynamicShapes {
		pairs = append(pairs, kv{"disable_dynamic_shapes", "true"})
	}

	keyPtrs := make([]*byte, len(pairs))
	valPtrs := make([]*byte, len(pairs))
	for i, p := range pairs {
		k, err := stringToCString(p.k)
		if err != nil {
			return fmt.Errorf("encode key %q: %w", p.k, err)
		}
		v, err := stringToCString(p.v)
		if err != nil {
			return fmt.Errorf("encode value %q: %w", p.v, err)
		}
		keyPtrs[i] = k
		valPtrs[i] = v
	}

	if o.engine.funcs.appendExecutionProviderOpenVINOV2 == nil {
		return fmt.Errorf("OpenVINO EP 未绑定：当前 onnxruntime.so 不支持 SessionOptionsAppendExecutionProvider_OpenVINO_V2")
	}

	status := o.engine.funcs.appendExecutionProviderOpenVINOV2(
		o.handle, &keyPtrs[0], &valPtrs[0], uintptr(len(pairs)),
	)
	return o.engine.checkStatus(status)
}

func (o *SessionOptions) Destroy() {
	if o.handle != 0 {
		o.engine.funcs.releaseSessionOptions(o.handle)
		o.handle = 0
	}
}

// NewSession 创建会话
//
// # Params:
//
//	modelPath: 模型路径
//	opts: Session 配置项
func (e *Engine) NewSession(modelPath string, opts *SessionOptions) (*Session, error) {
	var optHandle SessionOptionsHandle
	if opts != nil {
		optHandle = opts.handle
	}

	pathPtr, err := stringToPathPtr(modelPath)
	if err != nil {
		return nil, err
	}

	var h SessionHandle
	status := e.funcs.createSession(e.envHandle, pathPtr, optHandle, &h)
	if err := e.checkStatus(status); err != nil {
		return nil, err
	}

	s := &Session{
		handle: h,
		engine: e,
	}

	if err := s.initMetadata(); err != nil {
		s.Destroy()
		return nil, err
	}

	return s, nil
}

func (s *Session) initMetadata() error {
	// input
	inputCount, err := s.getInputCount()
	if err != nil {
		return err
	}
	s.InputNames = make([]string, inputCount)
	for i := 0; i < inputCount; i++ {
		name, err := s.getInputName(i)
		if err != nil {
			return err
		}
		s.InputNames[i] = name
	}

	// output
	outputCount, err := s.getOutputCount()
	if err != nil {
		return err
	}
	s.OutputNames = make([]string, outputCount)
	for i := 0; i < outputCount; i++ {
		name, err := s.getOutputName(i)
		if err != nil {
			return err
		}
		s.OutputNames[i] = name
	}

	return nil
}

func (s *Session) getInputCount() (int, error) {
	var count uintptr
	status := s.engine.funcs.sessionGetInputCount(s.handle, &count)
	return int(count), s.engine.checkStatus(status)
}

func (s *Session) getOutputCount() (int, error) {
	var count uintptr
	status := s.engine.funcs.sessionGetOutputCount(s.handle, &count)
	return int(count), s.engine.checkStatus(status)
}

func (s *Session) getInputName(index int) (string, error) {
	var allocator AllocatorHandle
	status := s.engine.funcs.getAllocatorWithDefaultOptions(&allocator)
	if err := s.engine.checkStatus(status); err != nil {
		return "", err
	}

	var namePtr *byte
	status = s.engine.funcs.sessionGetInputName(s.handle, uintptr(index), allocator, &namePtr)
	if err := s.engine.checkStatus(status); err != nil {
		return "", err
	}

	name := cStringToString(namePtr)
	// 释放内存
	s.engine.funcs.allocatorFree(allocator, unsafe.Pointer(namePtr))

	return name, nil
}

func (s *Session) getOutputName(index int) (string, error) {
	var allocator AllocatorHandle
	status := s.engine.funcs.getAllocatorWithDefaultOptions(&allocator)
	if err := s.engine.checkStatus(status); err != nil {
		return "", err
	}

	var namePtr *byte
	status = s.engine.funcs.sessionGetOutputName(s.handle, uintptr(index), allocator, &namePtr)
	if err := s.engine.checkStatus(status); err != nil {
		return "", err
	}

	name := cStringToString(namePtr)
	s.engine.funcs.allocatorFree(allocator, unsafe.Pointer(namePtr))

	return name, nil
}

func (s *Session) Destroy() {
	if s.handle != 0 {
		s.engine.funcs.releaseSession(s.handle)
		s.handle = 0
	}
}

// Run 执行推理
func (s *Session) Run(inputs map[string]*Value) (map[string]*Value, error) {
	inputCount := len(inputs)
	outputCount := len(s.OutputNames)

	// input
	inputNamePtrs := make([]unsafe.Pointer, inputCount)
	inputHandles := make([]ValueHandle, inputCount)
	i := 0
	for name, val := range inputs {
		cName, err := stringToCString(name)
		if err != nil {
			return nil, err
		}
		inputNamePtrs[i] = unsafe.Pointer(cName)
		inputHandles[i] = val.handle
		i++
	}

	// output
	outputNamePtrs := make([]unsafe.Pointer, outputCount)
	outputHandles := make([]ValueHandle, outputCount)
	for i, name := range s.OutputNames {
		cName, err := stringToCString(name)
		if err != nil {
			return nil, err
		}
		outputNamePtrs[i] = unsafe.Pointer(cName)
	}

	// 调用底层执行推理
	status := s.engine.funcs.run(
		s.handle,
		0,
		&inputNamePtrs[0],
		&inputHandles[0],
		uintptr(inputCount),
		&outputNamePtrs[0],
		uintptr(outputCount),
		&outputHandles[0],
	)

	if err := s.engine.checkStatus(status); err != nil {
		return nil, fmt.Errorf("failed to run session: %w", err)
	}

	results := make(map[string]*Value, outputCount)
	for i := 0; i < outputCount; i++ {
		results[s.OutputNames[i]] = &Value{
			handle: outputHandles[i],
			engine: s.engine,
		}
	}

	return results, nil
}
