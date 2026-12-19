# 11 Point Cloud Agent

## 概要

[10](../10_pointcloud_vqa/README.md)の質問応答を拡張し、点群の解析ツールを1つずつ選んで実行します。どのツールが何を返し、それが最終回答にどう使われたかを追うのが目標です。

```text
質問 → 次のツールを選択 → 実行 → 結果を記録
               ↑                     │
               └──── 追加調査 ───────┘
               └──── 終了 → 回答と実行履歴
```

## 実行方法

[環境構築](../README.md)後、ルートで `pixi run pointcloud-agent` を実行すると合成点群で計測・分類・検索を試せます。以下はこの章の `src` で実行します。

```bash
cd 11_pointcloud_agent/src
pixi run python query.py --index 1 -q "点数と形状を調べて、間引いたら何点になるか教えて。" --voxel-size 0.2
```

出力例

```text
[1] measure (rules)
[2] classify (rules)
[3] downsample (rules)
点数は1024点です。表面との平均誤差による推定候補は「直方体」です。ボクセル幅0.2で間引くと1024点から434点になります。
```

間引き後の点数は点の配置やボクセル幅で変化します。幅を `0.1` に変え、同じ点群で比べてみてください。

## 使用できるツール

| 名前 | 処理 | 戻り値 |
| --- | --- | --- |
| `measure` | XYZ座標を集計 | 点数、重心、外接箱、最長軸 |
| `classify` | 基本形状の当てはめ、または03のPointNet++ | 形状候補と誤差またはスコア |
| `search` | FAISSで近い特徴を検索 | 番号、クラス名、二乗L2距離 |
| `downsample` | Open3DのVoxel Downsampling | ボクセル幅と処理前後の点数 |

各ツールは同じ入力点群を参照します。間引きは点数の変化を調べる実験で、入力ファイルや後続の計測対象を変更しません。`--voxel-size` は入力座標と同じ単位の正の値を指定します。

## ツールの選び方

### ルールで選ぶ

質問のキーワードと、それまでに実行した結果を照合します。たとえば「形状は？」では最初に `classify` を実行します。基本形状に合わず結果が「不明」なら `search` も行い、近い例を示します。検索結果だけで物体を特定することはできません。

```bash
pixi run python query.py --index 2 -q "似た点群は？" --top-k 2
pixi run python query.py --index 1 -q "形状と大きさを調べて" --max-steps 1
pixi run python query.py --index 0 --interactive
```

`--interactive` では同じ点群に複数の質問を入力し、`q` で終了します。実行履歴は質問ごとに分かれます。

### LLMで選ぶ

```bash
pixi run python query.py --index 2 --llm -q "大きさを測り、近いものを2件探して。" --top-k 2
```

初回は08と同じ `Qwen/Qwen2.5-0.5B-Instruct` を取得します。`--llm ../models/my-chat-model` のようにモデルのパスも指定できます。LLMに質問、実行可能なツール、これまでの観測結果を渡し、次のような1個のJSONを求めます。

```json
{"tool": "measure"}
```

- 実行するのは登録済みの4種類だけです。パス、検索件数、ボクセル幅はCLIから受け取ります。
- 同じツールは1問につき1回までです。JSONが壊れていたり、候補にない名前が返ったりした場合は、ルールで次の処理を選びます。
- 観測後の `finish` 、全ツールの実行、または `--max-steps` の上限で終了します。上限は既定で5回です。
- 最後に集めた結果をLLMに渡して文章化します。実行履歴を見て、回答に必要なツールが使われたかを確認してください。

## 手持ちの点群とModelNet

```bash
pixi run python query.py --file ../data/sample.ply -q "点数と重心は？" --visualize
pixi run python query.py --dataset modelnet10 --index 150 -q "形状を分類して似た点群を探して" --top-k 3
```

デモは `0` が球、`1` が直方体、`2` が円柱です。`--file` はPLY、PCD、LAS、LAZ、XYZのNPYに対応します。デモの検索先は3種類の合成点群です。`--dataset modelnet10` または `modelnet40` ではtest内の番号を入力し、07の索引からtrainに属する点群を検索します。必要な02・03・07のデータは[09の準備手順](../09_pointcloud_captioning/README.md)に従ってください。

## 構成と実行履歴

| ファイル | 役割 |
| --- | --- |
| `src/config.py` | 既定の質問、ステップ上限、ボクセル幅 |
| `src/cloud_tools.py` | 各ツールの実装と登録 |
| `src/agent.py` | ツール選択、観測、終了判定、回答 |
| `src/query.py` | CLIと対話モード |
| `src/test_agent.py` | 観測結果に応じた追加調査、ツールの制限、間引きをテスト |
| `outputs/agent.json` | 質問別の実行履歴と回答 |

`history` の各項目には `question`、`trace`、`stop`、`answer` が入ります。`trace` 内の `planner` はルールなら `rules`、LLMなら `llm`、LLMの選択が無効でルールに戻った場合は `fallback` です。`observation` にツールが返した値をそのまま記録します。出力を残して比較する際は `--output ../outputs/agent2.json` などを指定してください。

[12 Multimodal 3D LLM](../12_multimodal_3d_llm/README.md) では、点群のベクトルを言語モデルの入力に結合する方法を学びます。
