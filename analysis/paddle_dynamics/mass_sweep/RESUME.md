# 計算の再開

kohei/module-layout (aa2324a) の中間成果。既存の XML と他の実験データは変更していない。
最後の計測バッチまで投入済み。並列ワーカーで完了しても CSV に書き出す前の結果があるため、強制終了せず現バッチの保存を待ち、それ以降の処理を保留した。

リポジトリのルートから次の順で実行できる。

~~~bash
cd analysis/paddle_dynamics/mass_sweep
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
../../../.venv/bin/python sweep.py --workers 16
../../../.venv/bin/python zoom.py --workers 12
../../../.venv/bin/python extend.py --workers 12
../../../.venv/bin/python diagnostics.py
python3 analyze.py --workers 8
~~~

sweep.py は data/measurements.csv の case, lam, beta, A, x を照合し、未計測点だけ追記する。zoom.py は 40° の追加点を data/zoom.csv に同様に追記する。両方の CSV を残す。mass.csv は各条件のモデル定数。diagnostics.py による刻み半減の比較 diagnostics.csv と代表波形 traces.csv は作成済み。再生成が不要なら diagnostics.py を省略できる。extend.py は3°で未収束の条件を最大640周期まで再計測し、extended.csv に保存する。analyze.py はこれらを結合して phase.csv, metrics.csv, fits.csv を計算する。計測は既存の .venv と g++、集計はシステムの python3 と pandas, scipy を使う。

延長計測、全体の同定・検証、作図と最終考察は保留中。実装途中の集計結果を確定値として扱わないこと。

最終チェックポイントは measurements.csv が34,367試行、zoom.csv が1,333試行。各ファイル内に重複キーと欠落列がないことを確認した。実行中のプロセスはなく、次の未実施工程は extend.py。
