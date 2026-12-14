import json
import os
import matplotlib.pyplot as plt
import pandas as pd


def main():
    files = []

    for filename in os.listdir("Experiments"):
        number = int(filename.split("_")[1].split(".")[0])
        files.append((number, filename))

    files.sort()

    groups = {}

    for number, filename in files:
        path = os.path.join("Experiments", filename)

        with open(path, "r") as f:
            experiment = json.load(f)

        if "evaluation" not in experiment:
            continue

        questions = []

        for run in experiment["runs"]:
            questions.append((run["id"], run["question"]))

        questions.sort()

        config = experiment["configuration"]
        model = config["llm_model"]
        strategy = config["strategy_name"]

        if "top_k" in config:
            strategy += f" (k={config['top_k']})"

        key = (model, tuple(questions))

        if key not in groups:
            groups[key] = {"labels": [], "em": [], "f1": []}

        groups[key]["labels"].append(strategy)
        groups[key]["em"].append(experiment["evaluation"]["em"] * 100)
        groups[key]["f1"].append(experiment["evaluation"]["f1"] * 100)

    if not groups:
        print("No scored experiments found.")
        return

    os.makedirs("plots", exist_ok=True)

    graph_number = 1

    for key, results in groups.items():
        model = key[0]
        questions = key[1]

        table = pd.DataFrame({"Exact Match": results["em"], "F1": results["f1"]}, index=results["labels"])

        table.plot(kind="barh", width=0.8, figsize=(10, 6), fontsize=16)

        axes = plt.gca()

        for bars in axes.containers:
            axes.bar_label(bars, fmt="%.1f", fontsize=14, fontweight="bold", padding=2)

        plt.xlim(0, 100)
        plt.xlabel("Score (%)", fontsize=16, fontweight="bold")
        plt.title(f"{model} ({len(questions)} questions)", fontsize=18, fontweight="bold")
        axes.legend(fontsize=13)
        plt.tight_layout()
        plt.savefig(f"plots/graph_{graph_number}.png")
        plt.close()

        graph_number += 1


if __name__ == "__main__":
    main()