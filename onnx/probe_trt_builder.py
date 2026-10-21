"""TRT 도구가 이 기계에서 실제로 도는지만 본다. 작은 그래프 하나.
⚠️ 학습이 GPU 18.4GB 를 쓰고 있다. workspace 를 256MB 로 묶어 침범하지 않는다."""
import numpy as np, tensorrt as trt, onnx
from onnx import helper, TensorProto
print("  tensorrt", trt.__version__)

# 2층 MLP ONNX 를 손으로 만든다 (torch 없이 — 이 venv 에 torch 를 안 넣었다)
D=64
W1=np.random.RandomState(0).randn(D,D).astype(np.float32); W2=np.random.RandomState(1).randn(D,D).astype(np.float32)
g=helper.make_graph(
    [helper.make_node("MatMul",["x","W1"],["h"]), helper.make_node("Relu",["h"],["r"]),
     helper.make_node("MatMul",["r","W2"],["y"])],
    "tiny",
    [helper.make_tensor_value_info("x",TensorProto.FLOAT,[1,D])],
    [helper.make_tensor_value_info("y",TensorProto.FLOAT,[1,D])],
    [helper.make_tensor("W1",TensorProto.FLOAT,[D,D],W1.flatten()),
     helper.make_tensor("W2",TensorProto.FLOAT,[D,D],W2.flatten())])
m=helper.make_model(g, opset_imports=[helper.make_opsetid("",17)])
onnx.checker.check_model(m)
blob=m.SerializeToString()
print("  ONNX 생성·검증 ✅")

L=trt.Logger(trt.Logger.WARNING)
b=trt.Builder(L); net=b.create_network(0)
p=trt.OnnxParser(net,L)
if not p.parse(blob):
    for i in range(p.num_errors): print("  🔴", p.get_error(i))
    raise SystemExit("파서 실패")
print("  OnnxParser ✅  layers", net.num_layers)
cfg=b.create_builder_config()
cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256<<20)   # 256MB 로 묶는다
for name,flag in (("fp32",None),("fp16",trt.BuilderFlag.FP16)):
    c=b.create_builder_config(); c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,256<<20)
    if flag is not None: c.set_flag(flag)
    eng=b.build_serialized_network(net,c)
    print(f"  엔진 빌드 {name}: {'✅ '+str(len(eng))+' B' if eng else '🔴 실패'}")
