import torch
import esm
import pandas as pd
import numpy as np
from pathlib import Path
import os

def main():
    # 1.加载小型ESM2模型
    model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
    batch_converter = alphabet.get_batch_converter()
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    model = model.to(device)


    # 2.准备几个示例蛋白序列
    data = [
        ("protein_1","MKTIIALSYIFCLVFADYKDDDDK"),
        ("protein_2", "GAVLIPFYWSTCMNQDEKRH"),
        ("protein_3", "MEEPQSDPSVEPPLSQETFSDLWKLLPEN"),
    ]

    # 3.转成模型输入
    batch_labels, batch_strs, batch_tokens = batch_converter(data)
    # print(batch_tokens.shape)
    batch_tokens = batch_tokens.to(device)
    # 4.向前传播，提取第六层表示
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[6], return_contacts=False)

    token_representations = results["representations"][6]

    # 5.对每条序列做mean pooling，得到蛋白级embedding
    embeddings = []
    for i, (_, seq) in enumerate(data):
        seq_len = len(seq)
        protein_embedding = token_representations [i,1:seq_len + 1].mean(0)
        embeddings.append(protein_embedding.cpu().numpy())

    embeddings = np.vstack(embeddings)

    # 6.保存结果
    output_dir = Path("src/results")
    output_dir.mkdir(exist_ok=True)

    np.save(output_dir / "esm_embeddings.npy",embeddings)

    df = pd.DataFrame(embeddings)
    df.insert(0,"protein_id",[x[0] for x in data])
    df.to_csv(output_dir / "esm_embeddigns.csv",index=False)

    print("Embedding shape:", embeddings.shape)
    print("Saved to results/esm_embeddings.npy")
    # print("Current working directory:")
    # print(Path.cwd())
    # print("Saved file:", (output_dir / "esm_embeddings.npy").absolute())
    # print(os.getcwd())
    # print(type(results))
    # print(results.keys())
    # print(type(results["representations"]))
    # print(results["representations"].keys())
    # print(results["representations"][6].shape)

if __name__ == "__main__":
    main()


