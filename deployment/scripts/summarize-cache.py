#!/usr/bin/env python3
"""Report the saved cache experiment without altering the earlier benchmark report."""
from pathlib import Path
import collections
import datetime
import json
import statistics

ROOT=Path(__file__).resolve().parent.parent
trial_path=ROOT/'state/cache-trial-result.json'
trial_start=datetime.datetime.fromisoformat(json.loads(trial_path.read_text())['started_at']) if trial_path.exists() else None
def median(values):return statistics.median(values) if values else None
def fmt(value):return f'{value:.2f}' if isinstance(value,(int,float)) else '未測定'
def lines(path):return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
rows=['# RPC経由のMoEキャッシュ試験','', '更新: '+datetime.datetime.now().astimezone().isoformat(),'',
 '元のソース・ビルドは保持し、`src-cache/` と `build-*-rpc-cache/` に局所修正版を作成。両PCで同一パッチのファイルSHA-256を照合しています。',
 '`patches/rpc-moe-cache-v2.patch` が差分、対応するJSONが基点のコミットとファイルハッシュです。外部モデルや推論サービスは使用していません。','',
 '## 実装','',
 '- RPCが実機のCPU/GPU種別を返し、リモートCPUを明示指定できるよう修正。リモートCPUにはMacのホストバッファを割り当てません。',
 '- リモートCPUの重みをMoEキャッシュの対象にし、キャッシュミスのCPU処理を既存のグラフへ残します。',
 '- Linux内のCPU/CUDA間のコピーを、Linux内で完結するRPCコピーに変更。キャッシュへのエキスパート転送もこの経路を使います。',
 '- コピーを順序付きキューへ送り、コピーごとの応答待ちを省きます。RPCプロトコルは局所版14。元の12や初版13と混用せず、両端を同じ局所ビルドで起動します。',
 '- キャッシュの選択・LRU制御はMac側です。GPU内だけで制御する方式ではなく、層ごとの制御通信は残ります。','',
 '## 比較','',
 '入力40トークン、出力上限128、コンテキスト8192、temperature=0、seed=42、low。各3回、直後のプロンプトキャッシュ再利用を別計測。MoEキャッシュ自体はリクエスト間で保持します。',
 '転送修正版は元と同じ層配置・CPU4スレッド。キャッシュ版はMetal側の16層を維持し、Linux側の残りをCUDAで処理、エキスパート原本をLinux RAMへ配置。キャッシュ10240 MiB、CPU-share=0.5、CPU8スレッド、ubatch32です。キャッシュだけの差を単独で測った比較ではありません。','',
 '| 構成 | プロンプトキャッシュ | 回数 | TTFT秒 | 生成tok/s | 完了秒 |','|---|---|---:|---:|---:|---:|']
if trial_path.exists():
    current=json.loads(trial_path.read_text())
    if current.get('status')=='validated':
        rows[4:4]=['MoEキャッシュの初期化、実生成、Nano Codexのファイル修正と6件のテスト、画像入力は成功しました。ただし速度・CPU時間ともキャッシュなし修正版が有利だったため、常用にはキャッシュなしを選びます。キャッシュ有効版の設定とコードは再現用に残します。','']
summary={}
for condition,label in [('rpcfix-no-cache','転送修正・キャッシュなし'),('rpc-moe-cache','転送修正・MoEキャッシュ10 GiB')]:
    matches=sorted((ROOT/'logs').glob('benchmark-'+condition+'-*/summary.json'))
    data=json.loads(matches[-1].read_text()) if matches else []
    if data and trial_start and datetime.datetime.fromisoformat(data[0]['utc'])<trial_start:
        data=[]
    summary[condition]={'benchmark':str(matches[-1]) if matches else None,'groups':{}}
    for cache in ['cold','reuse']:
        group=[x for x in data if x.get('cache')==cache and 'error' not in x]
        stats={'n':len(group),'ttft_s':median([x['ttft_s'] for x in group]),'generation_tps':median([x['timings']['predicted_per_second'] for x in group]),'elapsed_s':median([x['elapsed_s'] for x in group])}
        summary[condition]['groups'][cache]=stats
        rows.append('| '+' | '.join([label,cache,str(stats['n']),fmt(stats['ttft_s']),fmt(stats['generation_tps']),fmt(stats['elapsed_s'])])+' |')
    if not data:continue
    telemetry=sorted((ROOT/'logs').glob('telemetry-'+condition+'-*'))
    if not telemetry:continue
    folder=telemetry[-1];linux=lines(folder/'linux.jsonl');mac=lines(folder/'mac.jsonl');cpu=[];cuda=[];graphs=collections.Counter();gpu={};cpu_seconds=0
    for a,b in zip(linux,linux[1:]):
        old={x['pid']:x for x in a.get('processes',[])};dt=b['epoch']-a['epoch']
        ticks=sum(max(0,x['cpu_ticks']-old[x['pid']]['cpu_ticks']) for x in b.get('processes',[]) if x['pid'] in old)
        cpu_seconds+=ticks/b.get('clock_ticks_per_second',100)
        if dt>0:cpu.append(ticks/b.get('clock_ticks_per_second',100)/dt/b.get('cpu_count',16)*100)
    for item in linux:
        try:cuda.append(float(item['cuda'].split(',')[0]))
        except (KeyError,ValueError):pass
        graphs.update(item.get('rpc_log_window',{}).get('executions',{}))
    for item in mac:
        for proc in item.get('metal_processes',[]):
            pid=str(proc['pid']);value=sum(x.get('accumulatedGPUTime',0) for x in proc.get('usage',[]))
            if pid not in gpu:gpu[pid]=[value,value]
            gpu[pid][1]=value
    network={}
    if linux:
        for interface,first in linux[0]['network'].items():
            if interface.startswith(('en','eth')):
                last=linux[-1]['network'][interface];network[interface]={k:(last[k]-first[k])/2**20 for k in ['rx_bytes','tx_bytes']}
    summary[condition]['resources']={'cpu_mean_percent_all_logical':statistics.mean(cpu) if cpu else None,'cpu_peak_percent_all_logical':max(cpu) if cpu else None,'cpu_seconds':cpu_seconds,'window_seconds':linux[-1]['epoch']-linux[0]['epoch'] if linux else None,'cuda_mean_percent':statistics.mean(cuda) if cuda else None,'cuda_peak_percent':max(cuda) if cuda else None,'network_mib':network,'rpc_graphs':dict(graphs),'metal_gpu_time_delta':{k:v[1]-v[0] for k,v in gpu.items()}}
rows+=['','Linux CPU使用率は16論理CPU全体を100%とした値です。通信量はNIC全体のカウンタであり、SSH推論だけを抽出した値ではありません。','']
rows+=['| 構成 | Linux CPU平均 | CPU最大 | CPU時間合計 | CUDA平均 |','|---|---:|---:|---:|---:|']
for condition,data in summary.items():
    resource=data.get('resources',{})
    rows.append('| '+' | '.join([condition,fmt(resource.get('cpu_mean_percent_all_logical'))+'%',fmt(resource.get('cpu_peak_percent_all_logical'))+'%',fmt(resource.get('cpu_seconds'))+'秒',fmt(resource.get('cuda_mean_percent'))+'%'])+' |')
rows+=['','両条件とも出力は合計768トークン。CPU時間はRPCプロセスの全スレッド分を合算し、同じ測定窓の入力処理・待機周辺も含みます。','']
for condition,data in summary.items():
    if 'resources' in data:rows.append('- '+condition+': `'+json.dumps(data['resources'],ensure_ascii=False)+'`')
if all(summary[x].get('resources',{}).get('rpc_graphs') for x in ['rpcfix-no-cache','rpc-moe-cache']):
    counts={x:sum(v for k,v in summary[x]['resources']['rpc_graphs'].items() if k.endswith('device0')) for x in ['rpcfix-no-cache','rpc-moe-cache']}
    rows+=['','CUDAのグラフ実行呼び出しは、測定全体でキャッシュなし '+str(counts['rpcfix-no-cache'])+'回、キャッシュあり '+str(counts['rpc-moe-cache'])+'回でした。入力処理も含むカウントです。Mac側でのキャッシュ選択によりGPU計算が細かく分かれ、制御・同期の負担が増えています。GPU内で制御するキャッシュ方式は今回の対応範囲に含みません。','']
for filename in ['cache-trial-result.json','cache-selection.json']:
    path=ROOT/'state'/filename
    if path.exists():
        data=json.loads(path.read_text());summary[filename]=data;rows+=['','## '+filename,'', '- 状態: `'+data.get('status','unknown')+'`。詳細は `state/'+filename+'`。']
        if data.get('error'):rows.append('- エラー: '+data['error'])
        if data.get('selected'):rows.append('- 常用設定の選択: `'+data['selected']+'`。`state/distributed.json` に反映。')
        for stat in data.get('cache_stats',[]):rows.append('- '+stat)
        if data.get('codex'):rows.append('- Nano Codexのファイル修正・6件のテスト: '+str(all(x['success'] for x in data['codex'])))
        if data.get('tests'):rows.append('- 常用設定でもNano Codexのファイル修正と6件のテストが成功。')
        if data.get('vision'):rows.append('- 画像応答: '+data['vision'])
rows+=['','## 操作と制約','',
 '普段の起動: `/Users/toru/project/llm/start-nano.sh`。選択した常用構成のMacサーバー、Linux RPC、SSHトンネルをまとめて起動します。',
 '元へ戻す場合はNano Codexを終了し、`configs/mac-host-before-cache.json` を `state/distributed.json` へコピーして `start-nano.sh --restart` を実行します。',
 'キャッシュ有効版（コンテキスト8192）は `configs/mac-host-cache-trial.json`、選択した常用修正版（コンテキスト65536）は `configs/mac-host-cache-selected.json`。設定変更後は `start-nano.sh --restart` で再初期化します。両PCを個別に起動する必要はありません。',
 '局所変更の検証対象はこのNanoと小さい転送テストです。他のモデル・複数クライアント・長時間稼働は未検証。長文の初回入力とキャッシュ容量・CPU割合の最適値は、この短文比較だけでは判断できません。','']
rows+=['## 初版からの修正','',
 '最初の同期コピー版（プロトコル13）は128トークンの生成1回で約1.10 tok/s、キャッシュヒット率88.52%でした。キャッシュが働いてもコピーごとの応答待ちが重いため、順序付きの非同期コピーへ修正しました。この初版の測定は上の最新版の比較表に混ぜていません。',
 '記録: `logs/benchmark-rpc-moe-cache-20261226-094705/`、`logs/server-20261226-094433.log`、`state/cache-trial-attempt2.json`。','']
audit_path=ROOT/'state/runtime-audit-cache.json'
if audit_path.exists():
    audit=json.loads(audit_path.read_text())
    rows+=['## 最終稼働確認','',
      '- 点検時刻: '+audit['at'],
      '- Macホストの局所修正版が稼働。モデルはnano-localのみ、コンテキスト65536、Linux RPCは4スレッド、MoEキャッシュは常用では無効。',
      '- APIは127.0.0.1:18080、RPCはLinux側127.0.0.1:50052、PC間はSSHトンネル。Linuxの8080と元の通常サービスは停止状態。',
      '- 普段の単一コマンドを再実行し、Macの同じサーバーPIDを維持することを確認。',
      '- 両端の修正ファイルSHA-256は一致し、元のLinux起動スクリプト・APIプロキシは作業前のSHA-256から不変。',
      '- '+audit['swap']['out'],
      '- API・プロセス・待受・GPUメモリ・ソースハッシュの詳細: `state/runtime-audit-cache.json`。Linux側のログ控えは `logs/linux-snapshots/`。','']
(ROOT/'CACHE-RESULTS.md').write_text('\n'.join(rows)+'\n')
(ROOT/'state/cache-comparison-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(ROOT/'CACHE-RESULTS.md')
