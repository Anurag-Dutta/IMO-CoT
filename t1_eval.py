import json

def similarity(a, b):
    a = ' '.join(str(a).lower().strip().split())
    b = ' '.join(str(b).lower().strip().split())
    if a == b:
        return 1.0
    sa = set(a.split())
    sb = set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

with open('data.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

with open('....txt', 'r', encoding='utf-8') as f:
    answers = [line.strip() for line in f]

total = 0
correct = 0
for i, x in enumerate(data):
    gt = x.get("final_answer")
    if i < len(answers):
        pred = answers[i]
        if gt and pred:
            total += 1
            if similarity(pred, gt) >= 0.75:
                correct += 1
acc = correct / total * 100 if total else 0
print(f"Accuracy: {acc:.2f}% ({correct}/{total})")
