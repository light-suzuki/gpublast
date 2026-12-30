# SeqRoute の使い方

最初に `bench` で、パソコンと参照配列に合う検索方法を調べます。
次からは `-d` に測定したフォルダー、`-q` に調べる配列、`-o` に結果の保存先を指定します。

```powershell
.\seqroute.exe bench -r genome.fa -o measured
.\seqroute.exe -d measured -q reads.fq.gz -o positions.tsv
```

[配布ページ](https://github.com/light-suzuki/seqroute/releases)から Windows x86-64 用の ZIP か Linux x86-64 用の tar.gz を選んで展開してください。
以下は Windows の PowerShell で展開先から実行する例です。Linux と WSL2 Ubuntu では `.\seqroute.exe` を `./seqroute` に置き換えます。
Linux 版は glibc を使います。検索オプションは `seqroute search --help` で確認できます。

| 調べたいこと | コマンド | 選択の対象 |
| --- | --- | --- |
| ゲノム上のどこに由来するか | `seqroute -d measured -q reads.fa -o positions.tsv` | CUDA版GPUBLAST、BLAST+、minimap2 |
| 部分的に似た区間がどこにあるか | `seqroute blastn -d measured -q genes.fa -o local.tsv` | CUDA版GPUBLAST、BLAST+ |
| よく似た塩基配列を探す | `seqroute megablast -d measured -q genes.fa -o close.tsv` | CUDA版GPUBLAST、BLAST+ |
| BLAST+のE値や全ヒットを確認する | `seqroute blastn -d measured --native -q genes.fa -o ncbi.tsv` | BLAST+ |
| タンパク質や翻訳産物で最上位の配列を探す | `seqroute -d measured-aa -q peptides.fa -o best.tsv` | CUDA版GPUBLAST、BLAST+ |

実行先はファイルごとに決まります。ゲノムのフォルダーでは、タスク名を省くと `map` で位置を探します。
タンパク質や翻訳検索のフォルダーでは、測定時に指定したタスクを使います。GPUBLASTの検索はCUDAで実行します。

## まず GPU と転送速度を調べる

```powershell
.\seqroute.exe doctor --bench
```

CUDA 検索には対応する NVIDIA ドライバーが必要です。配布用の実行ファイルには GPU で使う PTX を収録しています。
`doctor` は現在の CUDA デバイスの名前と空き VRAM を表示します。取得できる環境では PCIe の世代とレーン数も表示します。
`--bench` で測るのは、メインメモリから GPU へコピーするときの速度です。SSD から読み出す時間は含みません。

## 最初に一度測って、自動で選ぶ

塩基配列の自動選択には64ビット版の Python 3.10 以降、BLAST+、minimap2 と CUDA を使います。
`blastn`、`makeblastdb`、`minimap2` を同じ端末から呼べるようにします。
参照には、10万塩基を超える配列があり、測定用の領域を十分に切り出せる未圧縮のゲノム FASTA を使います。

```powershell
.\seqroute.exe bench -r genome.fa -o measured
.\seqroute.exe -d measured -q reads.fq.gz
.\seqroute.exe -d measured -q reads.fq.gz -o positions.tsv
.\seqroute.exe blastn -d measured -q genes.fa -o hits.tsv
```

1. `bench` が参照用の索引を作り、CPU のスレッド数を変えて処理時間を測ります。最初は 150 塩基を64本、1,000塩基を16本の2条件で測ります。`--full` は12条件、`--extended` は23条件です。
2. `-o` を省くと実行計画だけを表示します。指定すると検索を実行し、実際に使ったソフト名を `provider`、設定を `engine`、選択理由を `reason`、出力形式を `format` に記録します。保存先には新しい名前を指定してください。
3. `map` はリードの由来位置を調べます。`blastn` と `megablast` は副次的な局所一致も評価して選びます。クエリの長さや本数が測定範囲を外れると、通常は BLAST+ に戻ります。`blastn-short` の自動経路は BLAST+ です。

最初の2条件では、測った本数と各条件で観測した長さの範囲に限って自動選択します。
検索中にGPUの空きメモリが不足した場合などは、結果を保存する前に別の検索先に切り替えます。
測定中にGPUの候補数やメモリ、ヒット数が上限に達した場合は、対象の方法を候補から外します。理由は検証記録の `capacity_rejected` で確認できます。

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
.\seqroute.exe doctor --bench --json > measured/current-hardware.json
```

このファイルがあると、参照配列の転送に余計にかかる時間を計算し、実測した短縮時間を使い切る場合は検証済みの外部ツールを選びます。ファイルが空のときや読み取れないときも外部ツールに戻り、理由を `hardware_probe_failed` と表示します。タンパク質検索でも同じ方法を使えます。検索のたびに転送速度を測ることはありません。

### 出力の列とE値

塩基配列の検索結果は、どのソフトで検索しても同じ10列のTSVで保存します。
`qseqid` と `sseqid` は配列名、`qstart`、`qend`、`sstart`、`send` はそれぞれの区間です。
位置は1から数え、両端を含めて左から小さい順に書きます。`strand` は両配列の相対的な向きです。
`score` の単位は `score_type`、実行した方法は `engine` に残ります。
CUDAの素点、BLAST+のビットスコア、minimap2のアラインメントスコアは尺度が異なります。

**E値やBLAST+が報告するヒットをすべて必要とする場合は、`--native` を付けます。**
BLAST+の12列の表（outfmt 6）をそのまま保存し、11列目にE値が入ります。
手元のBLAST+のデータベースをそのまま使う場合は `--blast-db` で接頭辞を指定します。
minimap2のPAFを保存する場合は `-x sr --raw` または `-x map-ont --raw` を指定します。
ペアエンドやスプライスを考慮する場合は、必要な設定でminimap2本体を使ってください。

```powershell
.\seqroute.exe blastn -d measured --native -q genes.fa -o blast.tsv
.\seqroute.exe blastn --blast-db ncbi_genome -q genes.fa -o from-db.tsv
.\seqroute.exe map -d measured -x sr --raw -q reads.fq.gz -o short.paf
```

## 既存のGPUBLASTコマンドでCUDAを指定する

従来のスクリプトは同梱の `gpublast` で動かせます。GPU検索だけを使う場合は [gpublast-cuda](https://github.com/light-suzuki/gpublast-cuda) にも独立版があります。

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
.\seqroute.exe bench --task blastp -r proteins.fa -q representative.fa -o measured-aa
.\seqroute.exe -d measured-aa -q peptides.fa -o best.tsv
.\seqroute.exe -d measured-aa --native -q peptides.fa -o all.tsv
```

GPU が選ばれた場合、ヒットがなかったクエリをまとめて BLAST+ で再検索します。
`tblastx` では、同じ最上位の対象に対して素点が並び、クエリか検索先の鎖の向きが異なる場合も、この再検索に含めます。
実行結果の JSON では、`deferred_strand_ties` がこの同点の件数、`cuda_misses` がヒットのなかった件数です。
`native_recovered_rows` は再検索で得た行の番号で、見出しを除いた最初の行を1と数えます。
GPU が候補から外した対象に、もっと強い一致がある場合は見落とすことがあります。
更新後は新しいフォルダーで `bench` を実行してください。古い設定での `tblastx` は BLAST+ を使います。
既存の BLAST+ データベースを使う場合は、`seqroute blastp --blast-db PREFIX -q peptides.fa -o all.tsv` と指定します。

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
