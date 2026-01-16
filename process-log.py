import csv

with open("output copy.log", "r") as f:
    data = f.read().split("\n")

# 打开CSV文件进行写入
with open("training_metrics.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile)
    # 写入表头
    writer.writerow(["step", "loss", "batch_loss", "score_pos", "score_neg", "score_gap", "avg_loss"])
    
    # 解析并写入数据
    for i in range(0, 300000, 3):
        try:
            line1 = data[i].strip()
            line2 = data[i + 1][4:].strip()
            line3 = data[i + 2].split("]")[1].strip()
            
            loss = float(line1.split(" ")[0])
            batch_loss = float(line1.split(" ")[1])
            score_gap = float(line2.split("|")[1].strip())
            score_pos = float(line2.split("|")[0].strip().split(" ")[0])
            score_neg = float(line2.split("|")[0].strip().split(" ")[1])
            step = int(line3.split(" ")[0])
            avg_loss = float(line3.split(" ")[1])
            
            # 写入一行数据
            writer.writerow([step, loss, batch_loss, score_pos, score_neg, score_gap, avg_loss])
        except (IndexError, ValueError):
            continue

print("✓ 数据已保存到 training_metrics.csv")


    
    