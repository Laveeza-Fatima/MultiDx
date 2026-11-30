from llm import client, call_llm, usage_summary, MODEL

print("Models available to your key:")
for m in sorted(client.models.list().data, key=lambda x: x.id):
    print(" ", m.id, "| context:", getattr(m, "context_window", "?"))

print("\nUsing model:", MODEL)
a = call_llm("List 3 causes of palatal swelling, one per line.", "test", 0)
print(a["text"], "\ncached:", a["cached"], "| usage:", a["usage"])
b = call_llm("List 3 causes of palatal swelling, one per line.", "test", 0)
print("second call cached:", b["cached"])
print(usage_summary())