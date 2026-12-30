# GPUBLAST 0.9 の使い方

[配布ページ](https://github.com/light-suzuki/gpublast/releases)で Windows x86-64 用の ZIP か Linux x86-64 用の tar.gz を選び、展開します。
以下は Windows の PowerShell で、展開先を開いて実行する例です。
Linux と WSL2 Ubuntu では先頭の `.\gpublast.exe` を `./gpublast` に置き換えてください。
Linux 用の実行ファイルは glibc を使います。動作を確認した環境は WSL2 の Ubuntu 24.04 です。
各コマンドの末尾に `--help` を付けると、使える引数を表示します。

## まず GPU と転送速度を調べる

```powershell
.\gpublast.exe doctor --bench
```

CUDA 検索には対応する NVIDIA ドライバーが必要です。配布用の実行ファイルには GPU で使う PTX を収録しています。
`doctor` は現在の CUDA デバイスの名前と空き VRAM を表示します。取得できる環境では PCIe の世代とレーン数も表示します。
`--bench` で測るのは、メインメモリから GPU へコピーするときの速度です。SSD から読み出す時間は含みません。

## 最初に一度測って、自動で選ぶ

塩基配列の自動選択には64ビット版の Python 3.10 以降、BLAST+、minimap2 と CUDA を使います。
`blastn`、`makeblastdb`、`minimap2` を同じ端末から呼べるようにします。
参照には、10万塩基を超える配列があり、測定用の領域を十分に切り出せる未圧縮のゲノム FASTA を使います。

```powershell
.\gpublast.exe bench -r genome.fa -o measured
.\gpublast.exe route --bundle measured --task map -q reads.fq.gz
.\gpublast.exe route --bundle measured --task map -q reads.fq.gz -o placements.txt
.\gpublast.exe route --bundle measured --task blastn -q genes.fa -o hits.txt
```

1. `bench` が参照用の索引を作り、CPU のスレッド数を変えて処理時間を測ります。最初は 150 塩基を64本、1,000塩基を16本の2条件で測ります。`--full` は12条件、`--extended` は23条件です。
2. `route` は `-o` を省くと実行計画だけを表示します。`-o` を付けると検索し、実際に使用したエンジン、出力形式、時間を JSON で知らせます。出力先には新しい名前を指定してください。
3. `map` はリードの由来位置を調べます。`blastn` と `megablast` は副次的な局所一致も評価して選びます。クエリの長さや本数が測定範囲を外れると、通常は BLAST+ に戻ります。`blastn-short` の自動経路は BLAST+ です。

マッピングでは、11、15、28 塩基の一致を起点にする3通りの CUDA 検索を比べます。
150塩基の試験で blastn 以外の方法が候補に残ると、別の位置から切り出した配列で再確認します。
各塩基を10%の確率で置き換え、挿入や欠失を合わせて3か所に加えます。
長い一致が途切れて元の位置を探せないときには、語長を短くした CUDA 検索も含めて選び直します。
結果は `map-validation.json` の `short_read_check` に残ります。
局所検索で CUDA が候補に残った場合は、別の場所から配列を切り出し、最大5組を追加で調べます。
同じクエリ、参照配列、鎖の上で、BLAST+ の各ヒットの区間と半分以上重なれば、そのヒットを検出したと数えます。
100 ビット以上のヒットを1件でも逃した場合や、全体の検出率が95%を下回った場合は、その長さと検索方法の組み合わせに BLAST+ を使います。
すべての副次ヒットが必要なときは、直接 BLAST+ を指定してください。

`measured/bench-summary.json` に選択結果と分岐にかかった時間が残ります。
`planning_us` はプログラム内の判定時間、`process_ms` は計画だけを出すプロセスの起動から終了までの時間です。
検索速度は別に、1回ずつプロセスを起動し、索引の読み出し、転送、検索、出力を含めて測ります。
OS のファイルキャッシュは消しません。参照配列、実行環境、ツールの版や主な設定を変えたら、新しい出力先で測り直してください。
測定ディレクトリには入力に由来する配列やファイル名も残るので、取り扱いは元のデータに合わせてください。

GPUの接続を変えた場合、次のように転送速度だけを測り直すこともできます。保存先は使用する測定ディレクトリです。

```powershell
.\gpublast.exe doctor --bench --json > measured/current-hardware.json
```

このファイルがあると、参照配列の転送に余計にかかる時間を計算し、実測した短縮時間を使い切る場合は検証済みの外部ツールを選びます。ファイルが空のときや読み取れないときも外部ツールに戻り、理由を `hardware_probe_failed` と表示します。タンパク質検索でも同じ方法を使えます。検索のたびに転送速度を測ることはありません。

### 出力形式を固定する場合

自動選択では出力の列がエンジンにより変わります。BLAST+ の12列が必要な場合は、次の例のように BLAST+ のタスク名と `--native` を指定します。`--task map` と `--native` は併用できません。
minimap2 の PAF を使う場合は `-x sr` または `-x map-ont` を指定します。
ここでのリードは1本ずつ扱います。ペアエンドやスプライスを考慮する場合は、必要な設定で minimap2 本体を使ってください。

```powershell
.\gpublast.exe route --bundle measured --task blastn --native -q genes.fa -o blast.tsv
.\gpublast.exe route --bundle measured --task map -x sr -q reads.fq.gz -o short.paf
```

## CUDA を指定して検索する

```powershell
.\gpublast.exe db build -i genome.fa -o dna.db
.\gpublast.exe doctor -d dna.db --bench
.\gpublast.exe blastn -d dna.db -q genes.fa -e 1e-5 -N 10 -o genes.tsv --stats genes.json
.\gpublast.exe map -d dna.db -q reads.fq.gz -a -o reads.sam
.\gpublast.exe blastp -d proteins.fa -q peptides.fa -o peptides.tsv
.\gpublast.exe blastx -d proteins.fa -q transcripts.fa -o translated.tsv
```

`doctor -d` の見積もりは固定のバッファに必要な容量です。クエリの辞書、追加のマスク、CUDA の実行環境などにも VRAM が必要です。
塩基配列の直接検索では `blastn` が11塩基、`megablast` が28塩基、`blastn-short` が7塩基の一致を起点にします。
`--outfmt 6` は列の配置を BLAST+ に合わせます。候補の拾い方と統計モデルが異なるため、ヒットや E 値には差が出ます。

## タンパク質と翻訳検索

| クエリ | 検索対象 | コマンド |
| --- | --- | --- |
| タンパク質 | タンパク質 | `blastp` |
| 塩基配列を翻訳 | タンパク質 | `blastx` |
| タンパク質 | 塩基配列を翻訳 | `tblastn` |
| 塩基配列を翻訳 | 塩基配列を翻訳 | `tblastx` |

最上位の配列と向きが分かればよい場合、普段の入力に近い、互いに異なる16本以上の配列で測定します。
タスクごとに参照とクエリの種類を合わせ、出力先を分けます。

```powershell
.\gpublast.exe bench --task blastp -r proteins.fa -q representative.fa -o measured-aa
.\gpublast.exe route --task blastp --best-hit --bundle measured-aa -q peptides.fa -o best.tsv
```

GPU が選ばれた場合、ヒットがなかったクエリをまとめて BLAST+ で再検索します。
`tblastx` では、同じ最上位の対象に対して素点が並び、クエリか検索先の鎖の向きが異なる場合も、この再検索に含めます。
実行結果の JSON では、`deferred_strand_ties` がこの同点の件数、`cuda_misses` がヒットのなかった件数です。
`native_recovered_rows` は再検索で得た行の番号で、見出しを除いた最初の行を1と数えます。
GPU が候補から外した対象に、もっと強い一致がある場合は見落とすことがあります。
更新後は新しいフォルダーで `bench` を実行してください。古い設定での `tblastx` は BLAST+ を使います。
全ヒットや BLAST+ の統計が必要な場合は、例えば `route --task blastp --blast-db PREFIX -q peptides.fa -o all.tsv` で既存の BLAST+ データベースを指定します。

## プライマーの向き

`pairs.tsv` は1行に組の名前、F、R をタブで区切って書きます。各配列は A、C、G、T の12塩基以上で、通常は5′から3′の順です。

```powershell
.\gpublast.exe primer --backend cuda -d dna.db -p pairs.tsv --input-orientation auto --sites sites.tsv --summary reactions.tsv -o products.tsv
```

- **書き順**　R の列を3′から5′の順で書いた場合は `--written-3to5 R` を追加します。塩基を置き換えずに文字列を逆順にします。両列なら F と R を別々に指定します。
- **配列の取り方**　`--input-orientation auto` はそのまま、R のみ逆相補、F のみ逆相補、両方を逆相補の最大4通りを調べます。配列が同じになる仮説はまとめます。
- **参照上の向き**　各仮説で両鎖を調べます。同じ鎖に並ぶ「＋／＋」「−／−」も結合部位として残ります。産物には互いに向き合う2か所が必要です。F と R の左右が入れ替わる場合や、同じプライマーを2か所で使う FF、RR も調べます。

[PrimerBLAST-OSS との連携](https://github.com/light-suzuki/primerblast-oss/blob/v0.4.0/docs/CUDA_REALIGN.md)では、BLAST+ で候補を集めてから、`--cuda-realign` で全長の再アラインメントを GPU に任せます。
PrimerBLAST-OSS で非圧縮の参照配列を使うときは、BLAST+ のデータベースと同じ FASTA から `samtools faidx genome.fa` などで索引を作ります。
`--blast-processes 8` は同時に実行する BLAST+ の上限です。1組を4通りの向きで調べる場合、重複を除いたクエリが4本なら、24スレッドを4プロセスに6スレッドずつ割り当てます。
検索上限に達したときの警告を確認してください。予測した産物が実際に増幅するかどうかは、この検索だけでは分かりません。

[測定結果](PERFORMANCE_0_9.md) ｜ [分岐条件](ROUTING.md) ｜ [タンパク質検索の制限](PROTEIN.md) ｜ [プライマーの例](PRIMER_ORIENTATION.md)
