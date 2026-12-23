import onnx



model = onnx.load("models/yamnet.onnx")

onnx.checker.check_model(model)

print("Model is valid")

print("\nFirst 10 operations:")

for node in model.graph.node[:10]:
    print(node.op_type)


print("\nLast 10 operations:")

for node in model.graph.node[-10:]:
    print(node.op_type)