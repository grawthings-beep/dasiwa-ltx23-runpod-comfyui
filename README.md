# DaSiWa WAN 2.2 · SynthSeduction v9 · RunPod

このrepoの標準イメージは **WAN 2.2用**。旧LTXコードは`archive/ltx23/`に退避し、コンテナには含めません。別イメージに、完成動画へ音だけを追加するLTX 2.3ワークフローを追加しました。旧イメージの`0.2.2`/`latest`タグは上書きしません。

## 任意追加: 画像＋録音したセリフから口パク動画（05・試験版）

**WAN v9を変更せず、生成後にLatentSync 1.6で口元を補正する別workflow**です。音声を新規生成するLTX版04とは別物。文字からの音声合成ではなく、用意したWAV/MP3等のセリフを使用します。

- Image: `ghcr.io/grawthings-beep/dasiwa-ltx23-runpod-comfyui:wan22-v9-lipsync-cu128`。Actionsの`lipsync-image`成功後に、同commitの`wan22-v9-lipsync-cu128-sha-<40桁SHA>`で固定。
- 環境変数: **`LIPSYNC_PROFILE=latentsync-1.6` / `AUDIO_PROFILE=none`**。全設定は[runpod.lipsync.env.example](runpod.lipsync.env.example)。通常イメージへ変数だけ追加しても使えません。
- workflow一覧 → `DaSiWa-LipSync` → `05_DaSiWa_v9_Image_Speech_LipSync`。
- 画像1枚と **0.5〜6秒のセリフ音声**をアップロード。動きのpromptを入力しRun。セリフの長さからWANのフレーム数を自動設定します。
- **1人・正面寄り・口を隠さない画像**が対象。生成前に顔検出と重みを確認。アニメ顔、横顔、小さな顔では失敗する場合があります。途中フレームで検出失敗した場合も、未補正の動画を成功扱いで保存しません。

処理順は **WAN 16fps → RIFE 32fps → 時刻を維持して25fps化 → LatentSync → SPAN 2x → 自動モザイク → 音付きMP4**。WAN本体・High/Low・4step・LoRA設定は既存01と同じ。口パクは20step/guidance1.5/512px顔クロップ、別プロセスで実行します。開始前にWANのGPUモデルをoffloadし、終了時に口パク側のプロセスを解放します。目・髪・背景を含む元フレームへ、固定口元マスクの補正範囲だけを再合成しますが、顔の同一性や口の自然さは保証しません。

最終出力はLatentSyncの標準に合わせた **25fps**。声の速度・内容を変更せずAACへ符号化し、尺は最大40ms未満の末尾無音追加で丸めます。音声を切る・映像を往復させる・最初の画像を差し込む処理はありません。**会話用でありシームレスループではありません**。口パク後にRIFEやフレーム削除を追加しないでください。従来の01〜03は変更しません。

口パクの追加重みは **5,504,392,562 bytes（約5.50 GB）**。LTXの約45GBは不要。通常WAN版はこの口パク用重みを取得しません。新規PodではWAN/全LoRA/余裕分と合わせて約65.1GBの**実空き容量**が必要です。出力・一時ファイルも見込み、実際に`/workspace`へマウントされたPodローカル100GBを目安にしてください。設定画面のサイズではなく`df -h /workspace`の空きを確認。Network Volume不要。RAM64GB以上を目安、GPU実ピーク・処理秒数は未計測です。口パク工程分だけ生成時間は増えます。

通常ComfyUIのTorch/CUDAを変更せず、専用venvへ依存を分離します。起動時pip/git/コンパイルなし。重みはrevision・サイズ・SHA256固定、既存の並列ダウンローダーで取得し、イメージには含めません。

**利用条件:** [InsightFace公式](https://github.com/deepinsight/insightface/tree/master/python-package)の学習済み`buffalo_l`（顔検出・106点ランドマーク）は**非商用研究目的限定**です。この配布構成をそのまま商用・販売用途に使えるとは案内できません。[LatentSync 1.6のモデル条件](https://huggingface.co/ByteDance/LatentSync-1.6)、[VAEの条件](https://huggingface.co/stabilityai/sd-vae-ft-mse)も確認してください。顔認証モデルは取得しません。

検証範囲: 長さ/リサンプル/音声維持/キャンセル/マスク外画素/グラフ接続の回帰試験。コンテナではCPU依存import、小型の実UNet音声・時間Attention、metaロード、実ONNX顔検出/ランドマーク、Comfyの実schemaと音付きMP4保存を検査します。**実チェックポイントでのGPU口パク推論・アニメの見た目・同期精度・VRAM・速度は未検証**です。

## 任意追加: 指定LTX repoのモデルで完成動画へ音声を追加

通常のWANイメージはCUDA12.8のままです。音声対応版は **`ghcr.io/grawthings-beep/dasiwa-ltx23-runpod-comfyui:wan22-v9-ltxaudio-cu130`**。Actions成功後、そのcommitの`wan22-v9-ltxaudio-cu130-sha-<40桁SHA>`タグで固定してください。起動済みPodのコードやイメージが自動更新されるわけではありません。

採用元: [ltx23-i2v-runpod / 5907bc8](https://github.com/grawthings-beep/ltx23-i2v-runpod/tree/5907bc8429c97942db1ee39fff2ce4f9995dd8e4)。既定の`dasiwa`プロファイルと同一の **DragonLeap V4 INT8 ConvRot**、Gemma FP8、text projection、video/audio VAEの5ファイルを、同じrevision・サイズ・SHA256で取得します。設定は`config/audio-models.json`。モデルを別精度へ変換せず、追加概念LoRA、DMD、巨大なノードパック群は移植しません。

これは**新規に組んだ試験的な動画→音声（V2A）派生**です。元repoは映像と音を同時に生成しますが、今回は完成MP4をVAEで参照化して、映像latentのdenoise maskを全0、音声を全1にして音だけをサンプリングします。公式Foley LoRAを使う構成ではありません。元repoでの音声品質が、この別モードでも再現できるとは保証しません。

使い方:

1. 従来の01〜03で動画を完成・保存する。モザイクを残す場合は**処理済みMP4**を使う。
2. workflow一覧 → `DaSiWa-Audio` → `04_DaSiWa_DragonLeap_V4_Add_Audio`。
3. 完成MP4を「Load Video」へアップロードし、音の内容・鳴るタイミングをpromptに入力 → Run。
4. 新しい音付きMP4を保存。元動画の音声は置換（混合ではない）。入力ファイルは上書きしない。

映像は固定版PyAV/FFmpegの**パケットコピー（`-c:v copy`相当）**で元の圧縮映像をそのままコピーします。アップスケール・RIFE・モザイク、解像度・fps・尺を維持し、LTXで映像を作り直すことはありません。音声のみAAC 192kbpsへ変換。配布OSの古いFFmpeg CLIによる可変fps末尾尺の再推定を避け、パケット時刻・長さを引き継ぎます。既存3本の生成設定・配置は変更していません。

制限・調整:

- 入力は1本のH.264/H.265 MP4、7秒以下。まず既存の5秒ループで試してください。複数映像ストリーム・不明な尺・その他のcodecは黙って変換せずエラーにします。
- 音声参照用のコピーだけ24fps・長辺640以下へ縮小し、1+8n枚へ末尾パディング。16/32fps入力もタイムスタンプでリサンプルし、再生速度を変えません。完成映像の末尾を切ったりフレームを追加したりしません。音は元動画の尺へクロップ。
- `refine_audio=true`: 採用元のsampler設定を使用（Euler CFG++ / linear_quadratic / CFG1 / 8+4+2steps、後段denoise .4/.2）。`false`は8stepだけの試用設定で、品質が同じとは限りません。CFG1なのでnegative欄は設けません。
- `reference_max_side`を512/384にすると参照側のメモリ・計算量を減らせますが、音声の同期・内容が変わる可能性があります。生成秒数は未計測。
- `edge_fade_ms=20`で始終端のクリックを軽減します。**音そのもののループ一致・口パク同期・声質固定を保証するものではありません**。会話のために映像の口を動かす処理もありません。
- WANをGPUからoffloadした後、テキスト→動画VAE→LTX本体→音声VAEを順に処理し、最後にモデルを解放。繰り返し時もLTXのロード時間は必要です。24/32GB VRAMでOOMしない保証はなく、実GPU試験は未実施です。

RunPod音声版:

| 項目 | 値 |
|---|---|
| Image | 上記`wan22-v9-ltxaudio-cu130`の成功SHAタグ |
| HTTP port | `8188`（TCP追加なし） |
| Volume / mount | Podローカル **150 GB / `/workspace`**を目安。Network Volume不要 |
| Container disk | 30 GB以上 |
| CPU RAM | 96 GB以上、余裕があれば128 GB以上（実機ピーク未計測） |
| GPU / driver | CUDA13対応ホスト必須。48 GB VRAM以上に余裕、4090/5090はoffloadを伴う未検証枠 |
| Start command | 空欄 |
| 環境変数 | [runpod.audio.env.example](runpod.audio.env.example) |

[NVIDIAの対応表](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)ではCUDA13.xの最低ドライバー系列は580です。PodのGPU名だけでなくホストドライバーを確認してください。CUDAの実演算preflightは重み取得前に実行します。古いホストでCUDA12.8へ無理にフォールバックしたり、コンテナ内でホストドライバーを交換したりしません。

**追加重みは44,976,750,982 bytes（44.98 GB）**、WAN基本分と合計81.05 GB、全WAN LoRAを含めると約94.50 GB（検出器・出力・空き領域は別）。毎回取得する運用では、この転送時間が追加されます。音声対応版だけに含め、通常WAN版は追加DLゼロ。既存のXet並列・aria2再開・SHA検証を再利用し、モデル重みはイメージへ入れません。音声モデルを利用するHFアカウントで[作者の利用条件](https://huggingface.co/darksidewalker/DaSiWa-LTX2.3)への同意が必要です。Civitaiトークンだけではこの追加モデルは取得できません。

検証範囲: CPUでnative Comfy AV concat/splitとmask受け渡し、workflowスキーマ、実MP4の音声合成、映像パケット/SHA・PTS/DTS・fps・尺の維持、キャンセル時の片付けを検査。**チェックポイントを使った実GPU音声生成・音質/同期・速度・VRAMは未検証**。小さなCPUテストを実モデル推論成功と混同しません。

## RunPod設定

| 項目 | 値 |
|---|---|
| Image | `ghcr.io/grawthings-beep/dasiwa-ltx23-runpod-comfyui:wan22-v9-cu128`（検証後はSHAタグ固定推奨） |
| GPU | RTX 4090 / 5090を想定。GPU名での拒否なし。実機生成ベンチマークは未実施 |
| CPU RAM | 64 GB以上を目安、余裕があれば96 GB以上。VRAMだけで選ばない |
| Container disk | 30 GB |
| Volume disk | 80 GB以上（Podローカル。**Network Volumeは不要**） |
| Volume mount | `/workspace` |
| HTTP port | `8188` |
| TCP port | 不要 |
| Container start command / entrypoint | 空欄。イメージの既定を使う |

環境変数の全項目は [runpod.env.example](runpod.env.example)。RunPod Secretsの鍵アイコンからHF/Civitaiトークンを紐付けます。**古いLTXテンプレートの環境変数は引き継がず、このファイルを使ってください。**

### 2026-09-10: 初版のCivitai保存名不具合を修正

初版commit `1d8dedf`では、aria2にstdinでURLを渡しながら保存名をコマンドラインで指定していたため、保存名が無視されていました。ダウンロード後に存在しない`model.part`を検証し、`size, SHA256 or safetensors validation failed`と表示する実装不具合です。モデルの破損やGPU異常を意味するとは限りません。

修正版はURLごとの保存名指定に変更し、**実際のaria2 + ローカルHTTPサーバー**で旧不具合の再現、新経路の取得→SHA256確認→正式配置をCI・コンテナ両方で試験します。ファイル未存在・サイズ不一致・ハッシュ不一致・ヘッダー異常も別々に表示します。

同じPodローカルVolumeが残っている場合、旧版が`.staging/<SHA256>/`に残した取得済みファイルを全体検証してから再利用します（`RECOVERED high/low`）。破損・未完了ファイルや別モデルは採用しません。**旧SHAタグのまま再起動しても修正は入りません。** 成功した新しいSHAタグへ変更してください。既存のWAN用環境変数は変更不要です。

### ダウンロード元・アクセス権

1. [作者公式Hugging Face](https://huggingface.co/darksidewalker/DaSiWa-WAN2.2-I2V)で、HF_TOKENと同じアカウントから利用条件を確認・同意してください。これはユーザー本人が行う操作です。
2. `MODEL_SOURCE=auto`は公式HFのアクセス・サイズ・SHA256を確認し、利用可能ならXet。利用不可なら、Civitaiトークンを使って**同じv9ファイル**を取得します。
3. どちらにもアクセスできない場合、36 GBを取り始める前に明確なエラーで止まります。別checkpointやGGUFへのすり替えはありません。

`MODEL_SOURCE=hf`/`civitai`で取得元を固定することも可能。後者でもUMT5/VAEはComfy-Org公式HFから取得します。重み自体はGitやGHCRへ再配布しません。

## 使うworkflowは3本

### 02 Loopの一括生成（モザイクなし）

ComfyUIが開いたURLの末尾を **`/dasiwa/loop-batch`** にすると、バッチ専用画面が開きます。Dockerイメージを更新すれば使えます。新しい環境変数・モデルは不要です。モザイクを一切使わないPodでは、従来どおり `DOWNLOAD_MOSAIC_MODELS=0` で検出モデルの取得を省けます。

1. 画面の「batch.jsonのひな形」を保存し、画像名・プロンプト・LoRA設定を書きます。画像を同じZIPに入れ、`batch.json` はZIPの最上位に置きます。
2. ZIPを選んで「アップロードして開始」。`jobs` に書いた順番に1本ずつ生成します。前のMP4が保存されるまで次は投入しません。
3. 同じ画面の「MP4を保存」から取得。ファイルは `output/DaSiWa/batch/<バッチID>/` に連番で残ります。

```json
{
  "version": 1,
  "jobs": [
    {
      "image": "images/01.png",
      "prompt": "Fixed camera. The hair sways gently.\nThe motion returns to the starting pose.",
      "high": [],
      "low": [{"name": "wind.safetensors", "strength": 0.6}],
      "seed": 123456789
    },
    {
      "image": "images/02.jpg",
      "prompt": "The subject smiles and blinks once, then returns to the opening pose."
    }
  ]
}
```

- プロンプトは画像ごとに設定。複数行はJSON文字列内の `\n`。LoRAはHigh／Low各3枠、`[]` または省略でOFF。名前は専用画面の一覧から参照し、強度0もOFF。seedを省略すると元のLoopと同じ固定値です。
- 1〜30件、ZIPは展開前後とも100 MiBまで。PNG／JPG／WebPの静止画（1枚20 MiB、長辺4096 pxまで）。画像名の大文字小文字までJSONと一致させます。
- 元の02（5秒、RIFE、2倍SPAN）を使用し、モデル・寸法・サンプラーは変更しません。モザイクノードは含みません。別のジョブと同時には実行しないComfyUIの通常キューを利用します。
- 全件を最初に検査します。実行中にエラーが出たら後続は未実行になり、成功分は残ります。「現在の1本のあと停止」でも後続は投入しません。ブラウザを閉じてもPod稼働中は続きます。Pod再起動でキューは消えます。画面は直近の1バッチを表示し、過去のMP4・入力はディスクに残ります。

### 通常の手動生成

ComfyUIのworkflow一覧 → `DaSiWa-WAN`。

- `01_DaSiWa_v9_I2V`: 普通の画像→動画。
- `02_DaSiWa_v9_Loop`: 同じ画像を開始/終了の条件に使うループ候補生成。RIFE補間後に終端1枚を落として160フレーム/32 fps = **5秒**。
- `03_DaSiWa_v9_Loop_AutoMosaic`: 02と同じ生成・補間・拡大設定＋完成フレームへの自動モザイク。

画像をアップロードし、「Describe the motion」を書き、「Width / Height / Frames」でサイズを設定してRun。
初期値: **720×960 / 81フレーム / 16 fps / 4ステップ合計（High 2 + Low 2）/ CFG 1 / Euler + Simple / Shift 5**。
3本とも後処理は **RIFE 4.9の2倍補間 → 2x NomosUni SPAN → 1440×1920・32 fps保存**。通常I2Vは161枚（約5.03秒）、Loopは160枚（5秒）。生成モデル・解像度・ステップは変更していません。
seedは比較しやすいよう固定。変化を出すときはHIGH側の`noise_seed`を変えます。

モデルには高速化蒸留が内蔵されています。**この標準構成ではLightX2V・Lightningなどの高速化LoRAをさらに重ねません。** 追加の概念LoRAは下記の任意スロットから選択できます。LTX LoRAはWANと互換性がありません。

### 追加LoRA

3本のworkflowに **HIGH LoRA / LOW LoRA 各3枠**を追加。既存の3本を更新し、似た派生workflowは増やしません。旧ブラウザータブには古いグラフが残ることがあるため、更新後は `DaSiWa-WAN` 一覧から開き直してください。

- 各枠の `lora_1` 等でファイルを選び、対応する `enabled_1` 等をON。`strength_1` 等で強度を調節します。
- **初期状態は全枠OFF / None**。OFFまたは強度0ではファイルを読み込まず、モデルのclone/patchもしません。4 steps / CFG 1 / Shift 5 / RIFE / SPAN / モザイクの設定は維持。
- 選択肢は該当High/Low側の既知ファイルだけ。windはLow限定。取り違え・同一ファイルの二重選択・ONなのにNone・モデルキー一致ゼロ・通常LoRAの形状不一致はエラーで停止します。
- 強度1.0はUIの中立な初期値で、作者推奨値や最適値ではありません。以前の強度を引き継がず、一組ずつOFFと比較してください。
- iroiroのLow側5本は **WAN 2.1 I2V 720p 14B用を転用する試験枠**。ログにexperimentalと表示します。DaSiWaでの生成品質・ループ適性・配布LoRAの実GPU互換性は未検証です。
- ComfyUI標準の可逆モデルパッチとして適用し、UMT5には適用しません。永久merge・追加の生LoRAキャッシュなし。ON時にはパッチ用RAM/VRAMと読み込み時間が増え得ます。

| `LORA_PROFILE` | ダウンロード対象 | 追加サイズ |
|---|---|---:|
| `ondemand`（既定） | HIGH 19本・LOW 20本を表示。ONかつ強度が0でない枠だけ初回実行時に取得 | 起動時 0 GB |
| `all` | 39本：従来の21本＋Hugging Faceから新規9組（JOIは取得先のみ変更） | 13.45 GB |
| `core` | NSFW-22 High/Low、SmoothXXXAnimation High/Low、wind Lowの5本 | 2.15 GB |
| `none` | 追加LoRAなし。選択欄は残り、OFFで実行可能 | 0 |

旧テンプレートの `LORA_PROFILE=all` は一括取得のまま。高速起動する場合は `ondemand` に変更してください。同一Podで取得済みのファイルは再利用。初めて使う枠のダウンロード・検証はその生成の所要時間に含まれ、取得失敗時は生成を停止します。`DOWNLOAD_MODELS=0` や他のprofileでは配置済みの候補のみ表示します。保存済みファイルはprofile変更で削除せず、該当側の選択肢に残します。追加サイズはallが13,454,726,400 bytes、coreが2,147,456,040 bytes。allは本体/後処理と合わせ **49.53 GB**、モザイク検出器は別途約19 MB。80 GB PodローカルVolumeの目安は変更なしですが、出力や古いモデルを溜める場合は空き容量に注意してください。

取得先・サイズ・SHA256は`config/loras.json`で指定。[uwgm/wanの固定リビジョン](https://huggingface.co/uwgm/wan/tree/7cf05ac615d5f3e290d2901c4364926e103871d0)の20本をHigh/Lowに振り分けています。JOIの2本は旧Civitai配布と同じSHA256なので、名前とIDを維持し、検証済みファイルが残っていれば再取得しません。HFはXet優先、失敗時aria2。Civitai専用の残り2本はmodelVersion/fileIdを指定してaria2。既存の`DOWNLOAD_WORKERS`を共有し、重みはGit/GHCRに含めません。

`HF_TOKEN`には `uwgm/nikke-civitai-backup` の読取権限、`CIVITAI_API_TOKEN`には追加LoRAの取得権限も必要です。非公開バックアップは取得時に`main`のHEADから**サイズ/SHA256一致を確認してcommitを固定**し転送します。同名ファイルの差し替えは停止し、無断で別重みに更新しません。他のHFはrevisionも固定済み。`MODEL_SOURCE=hf`と`LORA_PROFILE=all`はCivitai専用2本を取得できず停止するため、通常は `MODEL_SOURCE=auto` を使用してください。

全対象のアクセス・容量確認後に転送し、取得後はSHA256とsafetensorsヘッダー検証後に正式配置。`DOWNLOAD_MODELS=0`も選択profile全ファイルを検証します。未取得ファイルを成功扱いで隠しません。認証エラー時は権限を直すか、必要範囲にprofileを絞ってください。

### Loop Bridge（02 / 03）

一覧から新版を開き、VAE Decode と RIFE の間の「Loop Bridge」で選択。既存のタブや自分で保存した古いグラフには自動挿入されません。追加モデルと環境変数は不要です。03には従来どおり検出器が必要です（`DOWNLOAD_MOSAIC_MODELS=1`）。

| mode | 動作 | 追加WAN推論 |
|---|---|---|
| FAST | 従来の同一画像FLF。生成された81枚目を最後の補間に使う | なし |
| SMOOTH | 前後の短い区間で候補を探索し、信頼できる場合だけ双方向の光学フローで最大3枚を補正 | なし |
| AUTO（02/03既定） | SMOOTHの候補を先に評価。周期・速度・振幅・接続・見た目の全判定を通ったときだけ再生成を省略 | 判定が不確かな場合はPROと同じ33枚 |
| PRO（手動・実験） | SMOOTHと、動きの文脈を両端から与えて作り直した候補を比較 | 33枚のHIGH 2 + LOW 2ステップ |

PROは本編と同じLoRA適用済みモデル・Shift・元のテキスト条件を使用。追加パスはCFG 1 / Euler / Simple固定です。ZIP一括は従来のFASTのまま。バッチサイズ1、幅・高さは16の倍数、長さは4k+1（SMOOTHは17枚以上、AUTO/PROは37枚以上）を使います。

81枚の場合、先頭を0として、64〜72の9枚と9〜16の8枚をネイティブのWanFirstLastFrameToVideoへ渡します。間の16枚（73〜79と0〜8）が生成対象です。圧縮単位の揃う参照部分は本編LOWの潜在表現を引き継ぎ、先頭の単独フレームはVAEの再エンコードを使います。時間マスクで中央4区画を更新しますが、計算自体は参照込みの33枚です。前後の重なり内で各1か所の接続位置を選び、色と位置の小さなずれを補正します。選んだ位置によっては重なりの一部も置き換わります。

AUTO・SMOOTH・PROは採用した80枚の末尾と実際の先頭をRIFEで補間。**RIFEのloopは必ずON**、後段のtrimはOFF。先頭を補間用に一時的に末尾に置き、保存時に重複させません。RIFE ONは160枚/32fps、OFFは80枚/16fpsでいずれも5秒。03はその後に拡大→モザイク→MP4の順です。

**周期のある動き（AUTO / SMOOTH / PRO）**：境界を除いた本編から領域ごとの動きの方向・速度を測り、4〜12コマ周期（16fpsで0.25〜0.75秒）が3回以上安定して続くか自動判定します。両側と境界中央の各1周期で、速度が本編の62%未満、振幅が60%未満、または過大・周期不一致の補正は不採用です。元の境界も不十分なら、本編の連続した短い区間を再利用する候補を比較します。前後両方で絵と動きが合う場合だけ、境界の最大23コマを置換するため、その区間の表情なども繰り返されることがあります。合わなければ無理に置換しません。追加のWan推論・設定・モデルは不要です。

ログ `[dasiwa-bridge]`：`auto=skip` は追加推論なし、`auto=pro reason=...` は再生成あり。判定は見た目の保証ではありません。強制的に再生成を試すにはPROを選択。`period=7` は補間前7コマ周期、`period=none` は周期補正なし。速度・振幅の比は本編基準で1.00が同程度です。`selected=bridge` は再生成、`selected=cycle` は本編区間の再利用、`flow/endpoint/circular` は通常のSMOOTH処理。`rejected=rhythm` は再生成の速度・振幅・周期の不一致、`rejected=join` はつなぎ目の急変、`repair=unmatched` は再利用候補なし。GPUエラーなど実行失敗は隠しません。HIGHのseedは固定したまま、`bridge_seed` だけ変えると、ComfyUIキャッシュが残る限り境界から再試行できます。推論回数が増えるため速度を優先するならSMOOTHを選びます。

入力画像の差し込みや逆再生は使いません。合成映像と模擬推論での試験であり、実際のWAN重みでの見た目と速度は未検証です。
**位置が近くても速度や表情の変化まで一致するとは限らず、完全シームレスは保証しません。** 固定カメラ・周期的な小さめの動き・開始姿勢へ戻るプロンプトが適しています。

プロンプトは見た目の列挙より「何が、どちらへ、どれくらい、どう繰り返すか」を記述。例: `Locked-off camera. A steady breeze moves the fabric in continuous gentle waves. The subject remains in place. The motion completes one cycle and returns smoothly to the starting pose.`
CFG 1ではnegativeは通常評価されません。`closed mouth, unchanged expression`など必要な状態をpositiveへ。

### RIFE・AIアップスケール（2026-09-16）

以前のwan-animate-runpodと同じ `rife49.pth` と `2xNomosUni_span_multijpg.safetensors` を使用。モデルの保存先・revision・サイズ・SHA256を固定し、起動時の並列ダウンロード対象に含めています。追加の環境変数は不要です。

- 処理順: **VAE decode → RIFE x2（生成解像度）→ Loopのみ終端1枚除去 → SPAN x2 → 03のみモザイク → MP4**。
- RIFEは1組ずつ推論、CUDAではFP16・ensemble OFF・コンパイルなし。前の組の右フレームを次の左に再利用します。CUDA OOM時はモデルを退避し、その組からGPU再試行。再度不足した場合のみCPU/FP32へ切り替えます。終了時にRIFE重みとwarp gridを解放します。
- SPANは標準のFP32入力時、ComfyUIにモデルの配置を1動画につき1度依頼します。従来と同じ512pxタイル・重なり32pxの合成マスクを動画内で再利用し、GPUではタイルを合成した後で1枚ずつCPUへ戻します。CUDA OOM時はそのフレームからComfyUI標準のタイル縮小再試行へ戻します。
- RIFEとSPANの`enabled`（02のSPANは保存ノードの`upscale_2x`）で個別にOFFにできます。**RIFEのFPS出力を保存ノードへ接続済み**なので、RIFE OFFなら保存も16 fpsへ戻ります。ノードのバイパスではなく、このスイッチを使ってください。
- Loopの終端処理はRIFEノードだけが担当。モザイクとSave MP4の`trim_last_frame`は両方OFFにしてください。81→161→160枚、OFF時は81→80枚で、どちらも5秒です。入力画像を途中へ差し込む処理はありません。
- 補間は動きの不連続感の改善候補ですが、生成済みの体の変形・誤った動作・ループの速度不一致を修復する保証はありません。SPANも元のディテールの完全復元を保証しません。
- 後処理時間とRAM使用量は増えます。160枚・1440×1920のfloat32 RGBだけで約5.3 GB、モザイク等の中間バッファは別途必要。CPU RAMは引き続き64 GB以上を目安にしてください。各工程の秒数は`[dasiwa-post]`ログに出します。実GPUでの追加秒数は未計測です。

RIFEは前repoと同じ固定版の純PyTorchアーキテクチャのみ同梱し、ノードパック全体・CuPy・Taichi等は追加しません。ライセンスは`custom_nodes/DaSiWa-WAN/RIFE-LICENSE.txt`。SPAN作者はHelaman、CC-BY-4.0: [モデル出典](https://openmodeldb.info/models/2x-NomosUni-span-multijpg)。

## 起動が速くなる設計

- **公式PyTorch CUDA 12.8 runtime**（ベースの圧縮サイズ4.43 GB）をdigest固定。devel、Jupyter、Manager、LTX/RTX/GGUFなど不要なノードパックなし。
- ComfyUIと依存関係をビルド時に導入。起動時pip/git/コンパイル/ComfyUI全体コピーなし。`/opt/ComfyUI`から直接起動。
- 基本4ファイルは**36,047,005,223 bytes（36.05 GB / 33.57 GiB）**。後処理2ファイルは**25,806,330 bytes（約26 MB）**。6ファイル合計36,072,811,553 bytes。すべてrevision・サイズ・SHA256固定。
- 自動モザイク用には別途 **18,846,815 bytes（約19 MB）** の検出モデルZIPを取得。SAM2などの大容量モデルは追加しません。初回展開後もZIPを検証元として保持します。
- 大きい順に3ファイル並列、Xet高速モード。HTTP取得はaria2最大16分割、再開対応。
- 作業先と完成先を同じファイルシステムに置き、検証後にrename。14 GBファイルをキャッシュからもう一度コピーしない。
- 一度検証したファイルはサイズ・mtime・検証記録が変わらなければ再ハッシュ不要。新規Podは毎回取得する前提。
- 認証・空き容量・CUDAを確認してから大容量取得。未完了モデルをComfyUIへ公開しない。

**画面が開いた時間と、生成準備完了時間を混同しません。** 8188はまず状態画面。全モデルの検証が終わってからComfyUIへ切り替えます。
`/workspace/wan22/config/startup-metrics.json`にフェーズ別秒数、モデル別転送+検証時間を記録。イメージpull/unpack時間と初回推論ロード時間は別です。

回線が実効1 Gbpsなら重み36 GBの転送だけで理論上約4.8分、実効10 Gbpsなら約29秒。これにイメージ展開・ディスク・検証時間が加わります。**Network Volumeなしで数十GBの初回取得をゼロ秒にすることはできず、起動秒数の保証はしません。**

## 生成の速度と品質

- 作者配布のFP8 mixed重みを`weight_dtype=default`で読み、再量子化しません。GGUF/Q4/NVFP4への変更なし。
- 4ステップはこの蒸留モデルの推奨値。非蒸留モデルのステップを勝手に削ったものではありません。
- PyTorch標準SDPA。SageAttention/TeaCache/FP8-fast/追加蒸留LoRA/`--fast`/torch.compileは既定で使いません。近似計算や初回コンパイルコストを避けます。
- UMT5をCPU固定しません。RIFE・モザイク開始前の一律のモデル退避をやめ、作業領域と予約VRAMが不足するときだけComfyUIに空きを要求します。VRAM容量やLoRAの変更などにより、再ロードが必要な場合があります。
- 新版02/03ではRIFEからSPANに順次渡し、対応GPUでは補間結果をCPUに戻さず拡大。03はモザイク処理用に拡大後の全フレームを保持します。RIFEの隣り合うペアで同じ入力の特徴量を再利用します（81枚で特徴抽出160→81回、補間は従来どおり80回）。
- SPANは同じ精度・512/32タイルで、空きVRAMに応じて最大4枚、2枚、1枚で処理。OOM時は未出力分だけ小分けで再試行。GPUのバッチ演算で丸め誤差が出る場合があります。
- 全3本にRIFE x2 / SPAN x2、03のみその後にモザイク。音声生成はなし。保存はMP4、H.264 CRF18・veryfast。生成解像度/フレーム数を下げません。
- VAEは通常decode。固定ComfyUIのOOM時tiled fallbackに任せます。タイル化は時間/画質特性が変わり得ます。

連続生成の時間比較は、同じGPU・画像・prompt・LoRAで初回を除き、HIGHのseedだけを変えた数回の `Prompt executed in` を比較します。入力が完全に同じだとComfyUIが処理を省略します。02/03ではプロンプト変更時に画像側のVAE処理を再利用できます（キャッシュが残る場合）。`[dasiwa-time]` は実行したHIGH・LOW・VAE等のノード時間、`[dasiwa-post]` は後処理。02はSPANとMP4を並行処理し、約5.31 GBの拡大後の全フレーム用バッファを省きます。`includes_span=True` はSPAN込み、`includes_rife=True` はRIFE込みの時間です。各秒数は合算しません。

Dockerビルド時に実SPAN重みと固定版ComfyUIのタイル合成結果をCPUで画素単位に比較します。**GPU未接続のCIでは実生成の品質・速度は評価できません。**

## 自動モザイク（03専用）

同所有者のwan-animate-runpodの `WanAutoMosaicVideo` を移植。**入力画像には処理せず、RIFE・SPAN後の全フレームを検出→輪郭マスク→モザイク→MP4保存**します。補間で後から未処理のフレームを追加しません。追加LoRAは不要。

- 既定は `JUST` / confidence `0.30` / IoU `0.50` / **block_size `20`（出力画像上のpx、1px刻み）** / max_gap_frames `3`（出力フレーム単位）。新規ノードと配布UI/API workflowの両方に反映しています。
- 画像版・ローカル動画版と同じく、全画面を `floor(幅/粒サイズ) × floor(高さ/粒サイズ)` にバイリニア縮小し、最近傍拡大した粒を輪郭マスク内にだけ適用します。範囲が動いても格子は動きません。割り切れない寸法では粒幅に丸めが入り、MP4圧縮による色の差は残ります。
- 既存workflowの数値は自動変更しません。`block_size=0` は互換用の自動サイズ（短辺1440なら29px）のままです。20pxにそろえる場合は保存済みworkflowでも `20` に設定するか、更新された `03_DaSiWa_v9_Loop_AutoMosaic` を開き直してください。
- この変更はコンテナ内のノード実装も含みます。GitHubでの更新だけでは起動済みPodは変わりません。更新commitのイメージビルド成功後、そのSHAタグを指定した環境で使用してください。workflow JSONだけの更新では粒の描画方式は変わりません。
- 対象は以前と同じ `pussy,penis,testicles`。`anus`、`nipples`、断面・透視クラスは既定対象外。輪郭の少量拡張があるので、隣接領域に重なる可能性までは排除しません。
- JUSTは検出輪郭を少量広げる方式。WIDE/SAFEは余裕のある楕円も追加。画面固定のモザイク格子により、マスク移動でタイルが泳ぐのを抑えます。
- RIFEでループ終端1枚を除いた後の160フレーム間で、最大3フレームの短い検出抜けを継ぎ目も含め補間。モザイクとSave MP4の `trim_last_frame` は**両方OFF**のままにしてください（二重削除防止）。
- `device=auto` は再利用可能な空きVRAMが2 GiB以上なら検出にGPUを利用。OOM時は当該フレームからCPUへ切り替え。検出を間引きません。`cpu` はGPUを使わず、検出は遅くなる場合があります。
- 処理失敗は生成エラーとして停止。未処理MP4へのフォールバック保存なし。ただし**検出ゼロは処理エラーではなく、その部分は未処理のまま**です。検出漏れ・誤検出があるので出力全体の目視確認は必要です。正確な範囲や完全な隠蔽は保証しません。

検出器は [作者のAnime NSFW Detection v5.0](https://civitai.com/models/1313556?modelVersionId=2266294)（YOLO11s-seg）。作者の用途はアニメ画像で、実写・白黒漫画は適用範囲外。元ファイルはGit/GHCRへ再配布しません。

**既存WAN環境変数のままで有効**。`DOWNLOAD_MOSAIC_MODELS=1` が既定値です。Civitaiの取得権限がある既存の `CIVITAI_API_TOKEN`（または `CIVITAI_TOKEN`）が必要。配布ZIPのサイズ・SHA256・ZIP CRCを検証し、期待したPTファイルだけを安全に展開します。モデルは `/workspace/wan22/models/auto_mosaic/`、ComfyUIに同じパスを登録。読み込み時もハッシュ検証します。

起動時に検出モデルの実読み込み・クラス名・小さなCPU推論を検査してからWANの大容量取得へ進みます。初回は検出器の取得・検査分の時間が追加されますが、pip/git/追加依存のインストールは起動時に実行しません。ultralyticsとOpenCVはイメージに同梱。

01/02しか使わない場合は `DOWNLOAD_MOSAIC_MODELS=0` で検出器の取得・起動検査を省略可能。その場合、モデル未取得の03は実行できません。`DOWNLOAD_MODELS=0` は検出器も含めオフライン検証のみ。

## GPUエラー

GPU名の判定や`CUDA_VISIBLE_DEVICES`強制変更はしません。最小CUDA実演算を確認し、失敗時はデバイスerrno・libcuda・バージョンを診断JSONへ保存。重要な低レベル情報は通常ログにも出します。
8188の「診断ファイルを保存」で取得できます。JSONにはPod/GPU識別子を含むため私的に共有してください。トークンや署名付きURLはログへ出しません。
失敗画面は既定900秒保持。**これはPodを停止する機能ではなく、課金が自動停止するわけではありません。** ホストUVM/ドライバ障害をコンテナから修復したとは主張しません。

## 検証・再現性

```bash
python scripts/workflows.py --check
python -m unittest discover -s tests -v
docker build -t dasiwa-wan:test .
```

Docker buildは実aria2によるHTTP取得・配置の回帰試験に加えて、実際のComfyUIをCPUで起動して3本のworkflowのノード・入力・接続型を照合します。**実際の固定RIFE/SPAN重み**を一時取得し、4枚→補間・拡大→モザイク→MP4保存→6枚/32 fps/128×128のdecodeを試験。後処理OFFで3枚/16 fps/64×64、通常I2Vで7枚/32 fpsも試験します。テスト重みは同じDocker RUN内で削除し、配布イメージに残しません。CIにはCivitai認証情報がないため、**YOLO11s-segはランダム重みで保存・読み込み・CPU推論を試験し、配布検出モデルの精度は試験しません**。合成マスクで輪郭外不変・全フレーム処理・疑似GPU OOM→CPU再試行・エラー時停止を別途検証。公式検出重みの実読み込み検査はPod起動時に実行します。WAN重みのロード・GPU推論・生成品質・実速度はCI未検証です。

コード/テンプレート更新は依存関係レイヤーを再インストールせずにビルド可能。新しい公開タグは`wan22-v9-cu128`と`wan22-v9-cu128-sha-<full commit>`。既存のLTXタグは上書きしません。
旧LTXデータを`/workspace/ComfyUI`から削除する処理はありません。新WANは`/workspace/wan22`を利用し、編集済みの配布workflowはconfig内に退避してから更新します。

## 根拠・来歴

LoRA追加のDocker試験は合成LoRAと小さなCPUモデルを使い、実ComfyUI/V3ノードでclone→2段パッチ→forward→解除、OFF時の入力維持、不正形状の停止を検証します。実配布LoRAやWAN 14BのGPU生成品質を検証したという意味ではありません。

- [指定SeaArtアーカイブ](https://civarchive.com/seaart/models/8a74c3d7c313ee87c8476ee1b858bf39/versions/7dadb3c56a80037da8eaeb7f2cd0042b)
- [作者公式モデル・推奨sampler・利用条件](https://huggingface.co/darksidewalker/DaSiWa-WAN2.2-I2V)
- [High v9・SHA256・4step設定](https://civarchive.com/models/1981116?modelVersionId=2555640)
- [Low v9・SHA256](https://civarchive.com/models/1981116?modelVersionId=2555652)
- [HF Xetと環境変数](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)
- [aria2のinput-fileと保存名指定](https://aria2.github.io/manual/en/html/aria2c.html#cmdoption-o)
- [固定ComfyUI WANノード](https://github.com/Comfy-Org/ComfyUI/blob/a7b1d39d342d102f305797fb5ba12dc304d9c1f5/comfy_extras/nodes_wan.py)
- [固定RIFEアーキテクチャ（MIT）](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/blob/26545cc2dd95bc3d27f056016300673bdeee78f5/vfi_models/rife/rife_arch.py)（ローカル修正: warp gridのdevice/dtypeを入力に追従。推論式は変更なし）
- GPU診断/状態画面とその回帰テストは同所有者のwan-animate-runpod `f63af08`から移植。
