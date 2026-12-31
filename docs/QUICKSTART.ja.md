# SeqRoute の使い方

コマンドラインから、CUDA版GPUBLAST、BLAST+、minimap2を使い分けます。
ゲノム上の位置を調べるときは、参照ゲノムの索引を一度作り、あとは調べたい配列を渡します。

```powershell
.\seqroute.exe index -r genome.fa -o ref
.\seqroute.exe -d ref -q reads.fa --explain
.\seqroute.exe -d ref -q reads.fa -o positions.tsv
```

`index` は試験検索を省きます。CPUのスレッド数、GPUの構成、空きVRAM、PCIeの接続、参照とクエリの大きさをもとに実行先を推定します。推定だけでは速度や精度は分かりません。手元の環境で比較してから選びたい場合は、最初に `bench` を使ってください。どちらも未使用のフォルダーに索引を作ります。

```powershell
.\seqroute.exe bench --once -r genome.fa -o measured
.\seqroute.exe -d measured -q measured/test-150-64.fa --explain
.\seqroute.exe -d measured -q reads.fq.gz -o positions.tsv
```

2行目は測定用に作った64本で、検索先を表示する例です。3行目では手元のFASTQを検索します。結果のファイル名が重なるときは、新しい名前を指定します。

`--once` を付けると、各条件を1回ずつ測ります。省くと3回ずつ測り、結果が安定するかも調べます。どちらでも、速度の比較に使う配列と精度を確かめる配列は分けて作ります。大量の短いリードをminimap2に直接渡す場合は `seqroute map -d measured -q reads.fq.gz -x sr -o reads.tsv` を使えます。

[配布ページ](https://github.com/light-suzuki/seqroute/releases)から Windows x86-64 用の ZIP か Linux x86-64 用の tar.gz を選んで展開してください。
以下は Windows の PowerShell で展開先から実行する例です。Linux と WSL2 Ubuntu では `.\seqroute.exe` を `./seqroute` に置き換えます。
Linux 版は glibc を使います。検索オプションは `seqroute search --help` で確認できます。

| 調べたいこと | コマンド | 選択の対象 |
| --- | --- | --- |
| ゲノム上のどこに由来するか | `seqroute -d measured -q reads.fa -o positions.tsv` | CUDA版GPUBLAST、BLAST+、minimap2 |
| 部分的に似た区間がどこにあるか | `seqroute blastn -d measured -q genes.fa -o local.tsv` | CUDA版GPUBLAST、BLAST+ |
| よく似た塩基配列を探す | `seqroute megablast -d measured -q genes.fa -o close.tsv` | CUDA版GPUBLAST、BLAST+ |
| プライマーの組ごとに増幅候補を探す | `seqroute primers -d measured -q pairs.tsv -o products.tsv` | CUDA版GPUBLAST |
| BLAST+のE値や全ヒットを確認する | `seqroute blastn -d measured --native -q genes.fa -o ncbi.tsv` | BLAST+ |
| タンパク質や翻訳産物で最上位の配列を探す | `seqroute -d measured-aa -q peptides.fa -o best.tsv` | CUDA版GPUBLAST、BLAST+ |

最初の検索先はファイルごとに決まります。ゲノムのフォルダーでは、タスク名を省くと `map` で位置を探します。
タンパク質や翻訳検索のフォルダーでは、測定時に指定したタスクを使います。GPUBLASTの検索はCUDAで実行します。

## まず GPU と転送速度を調べる

```powershell
.\seqroute.exe doctor --bench
.\seqroute.exe doctor -d measured --vram-mib 8192
.\seqroute.exe -d measured -q reads.fa --vram-mib 8192 --explain
```

CUDA 検索には対応する NVIDIA ドライバーが必要です。配布用の実行ファイルには GPU で使う PTX を収録しています。
`doctor` は現在の CUDA デバイスの名前と空き VRAM を表示します。取得できる環境では PCIe の世代とレーン数も表示します。
`--bench` で測るのは、メインメモリから GPU へコピーするときの速度です。SSD から読み出す時間は含みません。

測定後は `seqroute doctor -d measured --bench` で、参照データをGPUに送る時間の目安も確認できます。ゲノムのフォルダーを指定すると、固定のバッファに必要なVRAMの容量を表示します。タンパク質や翻訳検索のフォルダーを指定すると、測定時にCUDAを選んだ条件のうち、必要な容量が最も大きかったものを表示します。

2行目では、空きVRAMのうち最大8 GiBを使うと仮定して、固定の作業領域と一緒に収まる参照配列の長さを計算します。参照は1塩基あたり2ビット、あいまいな塩基を記録するためにさらに1ビットを使います。実際の検索ではクエリや辞書、CUDAの初期化などにもメモリーを使います。3行目では、検索用のバッファの見積もりが8 GiBを超えたら外部のソフトを選びます。GPU全体の使用量を制限する設定ではありません。

## 初回測定と実行先の選択

DNAの索引作成には64ビット版のPython 3.10以降、BLAST+、minimap2を使います。標準の測定と索引作成では、CUDAが使えない環境でもBLAST+とminimap2を利用できます。
`blastn`、`makeblastdb`、`minimap2` を同じ端末から呼べるようにします。
参照には未圧縮のゲノムFASTAを使います。`bench` には、10万塩基を超え、測定用の領域を十分に切り出せる配列が必要です。

```powershell
.\seqroute.exe bench -r genome.fa -o measured
.\seqroute.exe -d measured -q reads.fq.gz --explain
.\seqroute.exe -d measured -q reads.fq.gz -o positions.tsv
.\seqroute.exe blastn -d measured -q genes.fa -o hits.tsv
```

1. `bench` が参照用の索引を作り、CPU のスレッド数を変えて処理時間を測ります。標準では、90、150、250、500、1,000、2,000、3,000、5,000、10,000塩基の9種類で位置検索を試します。従来と同じ測定条件を指定する場合は、2条件の `--quick`、12条件の `--full`、23条件の `--extended` から選べます。
2. `-o` を省くと実行計画だけを表示します。指定すると検索して結果を保存します。保存先には新しい名前を指定してください。
3. `map` はリードの由来位置を調べます。`blastn` と `megablast` は副次的な局所一致も評価して選びます。クエリの長さや本数が測定範囲を外れると、通常は BLAST+ に戻ります。`blastn-short` の自動経路は BLAST+ です。

`--explain` を付けると、選んだソフトと理由、判定にかかった時間を英語で表示します。検索後は実際に使ったソフトと所要時間が分かります。省くと同じ情報をJSONで返します。`provider` はソフト名、`engine` は検索方法、`reason` は選択理由です。表示を変えても検索結果のファイルは変わりません。

標準の位置検索では、1ファイル4,096本まで、1本あたり75～12,000塩基を対象に、各配列の長さから所要時間を推定します。異なる長さの配列が混ざっている場合、該当する長さの範囲すべてで精度の条件を満たした方法を選びます。共通の候補がない場合や対象の範囲を外れた場合はblastnを使います。従来の `--quick` は測った本数と長さの範囲だけに適用します。

CUDAでは、まず11、15、28塩基のいずれかが一致する箇所を探し、その前後を照合してから、挿入・欠失を含む整列を計算します。90、150、250塩基では、各塩基を10%の確率で置き換えて挿入や欠失も加えた別の組で再確認します。minimap2では複数の長さをまとめて検索し、長さごとに精度を測ります。長さごとの時間は、1本の検索とまとめて検索した時間から推定します。記録は `map-validation.json` に残ります。

標準の `bench` と `index` で作った索引で位置を調べるときは、最初の検索で位置が見つからなかった配列をまとめてblastnに渡します。最後の列に各行の検索方法が入ります。すでに別の場所にヒットした配列は再検索しません。`--raw` や `-x sr` などで出力や方法を指定した場合も再検索はありません。

GPUの空きメモリーが足りない場合や整列の上限を超えた場合は、ファイル全体を外部のソフトに渡します。整列の上限を超えたときの `reason` は `cuda_extension_limit` です。

局所検索の `blastn` と `megablast` は、まず約150塩基64本と約1,000塩基16本で調べます。ほかの長さでも、位置検索で精度の基準を満たし、2組とも対応するBLAST+よりCUDAが速ければ、局所検索を別に測ります。`blastn` では11塩基、`megablast` では28塩基の一致を手がかりにするCUDAの結果を比較します。

局所検索でCUDAが候補に残れば、別の場所から切り出した5組でも調べます。1組でも精度の基準を満たさなければその長さではBLAST+に戻ります。1本だけの検索でも速度と精度の条件を満たした場合に限り、中間の本数にもCUDAを使います。`index` だけで作った索引では局所検索にBLAST+を使います。
同じクエリ、参照配列、鎖の上で、BLAST+ の各ヒットの区間と半分以上重なれば、そのヒットを検出したと数えます。
100 ビット以上のヒットを1件でも逃した場合や、全体の検出率が95%を下回った場合は、その長さと検索方法の組み合わせに BLAST+ を使います。
すべての副次ヒットが必要なときは、直接 BLAST+ を指定してください。

`measured/bench-summary.json` に選択結果と分岐にかかった時間が残ります。
`planning_us` はプログラム内の判定時間、`process_ms` は計画だけを出すプロセスの起動から終了までの時間です。
検索速度は別に、1回ずつプロセスを起動し、索引の読み出し、転送、検索、出力を含めて測ります。位置検索の推定時間には未配置の配列を再検索する時間が含まれません。実行後の `total_ms` には含まれます。
OS のファイルキャッシュは消しません。参照配列、実行環境、ツールの版や主な設定を変えたら、新しい出力先で測り直してください。
測定ディレクトリには入力に由来する配列やファイル名も残るので、取り扱いは元のデータに合わせてください。

`bench` で測定した後にGPUの接続を変えた場合、次のように転送速度だけを測り直すこともできます。保存先は使用する測定ディレクトリです。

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
タスクごとに参照とクエリの種類を合わせ、出力先を分けます。タンパク質や翻訳検索でも、測定を1回ずつにする場合は `bench` に `--once` を付けます。

```powershell
.\seqroute.exe bench --task blastp -r proteins.fa -q representative.fa -o measured-aa
.\seqroute.exe -d measured-aa -q peptides.fa -o best.tsv
.\seqroute.exe -d measured-aa --native -q peptides.fa -o all.tsv
```

標準では、入力全体のほかに本数を減らした組も試します。すべての組で精度と安定性、VRAMの条件を満たしても、速さが十分に変わらない組にはBLAST+を使います。測定の詳細は[タンパク質検索の説明](PROTEIN.md)を参照してください。

GPU が選ばれた場合、ヒットがなかったクエリをまとめて BLAST+ で再検索します。
`tblastx` では、同じ最上位の対象に対して素点が並び、クエリか検索先の鎖の向きが異なる場合も、この再検索に含めます。
実行結果の JSON では、`deferred_strand_ties` がこの同点の件数、`cuda_misses` がヒットのなかった件数です。
`native_recovered_rows` は再検索で得た行の番号で、見出しを除いた最初の行を1と数えます。
GPU が候補から外した対象に、もっと強い一致がある場合は見落とすことがあります。
パソコンや保存先を変えたときやソフトを更新したときは、新しいフォルダーで `bench` を実行してください。古い設定でのタンパク質検索と翻訳検索には BLAST+ を使います。
既存の BLAST+ データベースを使う場合は、`seqroute blastp --blast-db PREFIX -q peptides.fa -o all.tsv` と指定します。

## プライマーの向き

`seqroute primers` は CUDA 専用です。`-d` には `bench` で作ったフォルダーか、GPUBLAST の塩基配列データベースを指定します。入力の組数と、向きを変えて調べる場合の合計数を分けて表示します。
`pairs.tsv` は1行に組の名前、F、R をタブで区切って書きます。各配列は A、C、G、T の12塩基以上で、通常は5′から3′の順です。

```powershell
.\seqroute.exe primers -d measured -q pairs.tsv --explain
.\seqroute.exe primers -d measured -q pairs.tsv -o products.tsv --summary reactions.tsv
```

既定では向きを変えて最大4通りを調べます。指定した1通りだけを調べるには `--input-orientation as-supplied` を付けます。結合部位を一覧にする場合は、同梱の `gpublast` を使います。

```powershell
.\gpublast.exe primer --backend cuda -d measured/gp -p pairs.tsv --input-orientation auto --sites sites.tsv --summary pairs-detail.tsv -o products-detail.tsv
```

- **書き順**　R の列を3′から5′の順で書いた場合は `--written-3to5 R` を追加します。塩基を置き換えずに文字列を逆順にします。両列なら F と R を別々に指定します。
- **配列の取り方**　`--input-orientation auto` はそのまま、R のみ逆相補、F のみ逆相補、両方を逆相補の最大4通りを調べます。配列が同じになる仮説はまとめます。
- **参照上の向き**　各仮説で両鎖を調べます。同じ鎖に並ぶ「＋／＋」「−／−」も結合部位として残ります。産物には互いに向き合う2か所が必要です。F と R の左右が入れ替わる場合や、同じプライマーを2か所で使う FF、RR も調べます。

[PrimerBLAST-OSS との連携](https://github.com/light-suzuki/primerblast-oss/blob/v0.4.0/docs/CUDA_REALIGN.md)では、BLAST+ で候補を集めてから、`--cuda-realign` で全長の再アラインメントを GPU に任せます。
PrimerBLAST-OSS で非圧縮の参照配列を使うときは、BLAST+ のデータベースと同じ FASTA から `samtools faidx genome.fa` などで索引を作ります。
`--blast-processes 8` は同時に実行する BLAST+ の上限です。1組を4通りの向きで調べる場合、重複を除いたクエリが4本なら、24スレッドを4プロセスに6スレッドずつ割り当てます。
検索上限に達したときの警告を確認してください。予測した産物が実際に増幅するかどうかは、この検索だけでは分かりません。

[測定結果](PERFORMANCE_0_9.md) ｜ [分岐条件](ROUTING.md) ｜ [タンパク質検索の制限](PROTEIN.md) ｜ [プライマーの例](PRIMER_ORIENTATION.md)
