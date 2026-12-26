#!/usr/bin/env python3
"""Summarize saved measurements, retaining raw records for review."""
from pathlib import Path
import collections
import datetime
import json
import re
import statistics
import subprocess

ROOT=Path(__file__).resolve().parent.parent

def median(values):
    values=[x for x in values if isinstance(x,(int,float))]
    return statistics.median(values) if values else None

def number(x,digits=2):return f'{x:.{digits}f}' if isinstance(x,(int,float)) else '未確認'

def benchmark(condition):
    if condition=='distributed4':
        parts=[benchmark('distributed4-short'),benchmark('distributed4-long')]
        return [p for p,data in parts if p],sum((data for p,data in parts),[])
    lookup='distributed4' if condition=='distributed4-long' else condition
    matches=[]
    for p in sorted((ROOT/'logs').glob('benchmark-*/summary.json')):
        rows=json.loads(p.read_text())
        if rows and rows[0].get('condition')==lookup:matches.append((p,rows))
    return matches[-1] if matches else (None,[])

def edit_tests(condition):
    folders=sorted((ROOT/'logs').glob('codex-edit-'+condition+'-*'))
    if not folders:return None,[]
    p=folders[-1]/'summary.json'
    return (p,json.loads(p.read_text())) if p.exists() else (p,[])

def jsonlines(p):
    if not p.exists():return []
    rows=[]
    for line in p.read_text().splitlines():
        try:rows.append(json.loads(line))
        except ValueError:pass
    return rows

def resources_one(condition):
    folders=sorted((ROOT/'logs').glob('telemetry-'+condition+'-*'))
    folders=[p for p in folders if re.fullmatch('telemetry-'+re.escape(condition)+r'-\d{8}-\d{6}',p.name) and (p/'linux.jsonl').exists()]
    if not folders:return None,{}
    folder=folders[-1];lin=jsonlines(folder/'linux.jsonl');mac=jsonlines(folder/'mac.jsonl')
    cpu=[];cuda=[];metal=[];mac_cpu=[];graphs=collections.Counter()
    for a,b in zip(lin,lin[1:]):
        dt=b['epoch']-a['epoch'];old={x['pid']:x for x in a.get('processes',[])}
        ticks=sum(max(0,x['cpu_ticks']-old[x['pid']]['cpu_ticks']) for x in b.get('processes',[]) if x['pid'] in old)
        if dt>0:cpu.append(ticks/b.get('clock_ticks_per_second',100)/dt/b.get('cpu_count',16)*100)
    for row in lin:
        try:cuda.append(float(row['cuda'].split(',')[0].strip()))
        except (KeyError,ValueError):pass
        graphs.update(row.get('rpc_log_window',{}).get('executions',{}))
    for row in mac:
        value=row.get('metal',{}).get('Device Utilization %')
        if value is not None:metal.append(value)
        for line in row.get('cpu_processes','').splitlines():
            parts=line.split()
            if len(parts)>1:
                try:mac_cpu.append(float(parts[1]))
                except ValueError:pass
    network={}
    if lin:
        for interface,first in lin[0].get('network',{}).items():
            if interface.startswith(('en','eth')) and interface in lin[-1].get('network',{}):
                last=lin[-1]['network'][interface]
                network[interface]={'rx_mib':(last['rx_bytes']-first['rx_bytes'])/2**20,'tx_mib':(last['tx_bytes']-first['tx_bytes'])/2**20}
    gpu_times={}
    for row in mac:
        current={}
        for process in row.get('metal_processes',[]):
            pid=process['pid'];current[pid]=current.get(pid,0)+sum(x.get('accumulatedGPUTime',0) for x in process.get('usage',[]))
        for pid,total in current.items():
            if pid not in gpu_times:gpu_times[pid]=[total,total]
            gpu_times[pid][1]=total
    result={'samples_linux':len(lin),'samples_mac':len(mac),'linux_cpu_mean_percent_of_all_logical_cpus':statistics.mean(cpu) if cpu else 0,
      'linux_cpu_peak_percent_of_all_logical_cpus':max(cpu) if cpu else 0,'cuda_mean_percent':statistics.mean(cuda) if cuda else 0,
      'cuda_peak_percent':max(cuda) if cuda else 0,'metal_global_mean_percent':statistics.mean(metal) if metal else 0,
      'metal_global_peak_percent':max(metal) if metal else 0,'mac_llama_ps_cpu_mean_percent':statistics.mean(mac_cpu) if mac_cpu else 0,
      'linux_network_mib':network,'rpc_graph_executions':dict(graphs),'metal_gpu_time_delta_counter_units':{str(k):v[1]-v[0] for k,v in gpu_times.items()}}
    return folder,result

def resources(condition):
    if condition!='distributed4':return resources_one(condition)
    parts=[resources_one('distributed4-short'),resources_one('distributed4')]
    parts=[(p,d) for p,d in parts if d]
    if not parts:return None,{}
    result={'samples_linux':sum(d['samples_linux'] for p,d in parts),'samples_mac':sum(d['samples_mac'] for p,d in parts),
      'linux_network_mib':{},'rpc_graph_executions':{},'metal_gpu_time_delta_counter_units':{}}
    weights={'linux_cpu_mean_percent_of_all_logical_cpus':'samples_linux','cuda_mean_percent':'samples_linux',
      'metal_global_mean_percent':'samples_mac','mac_llama_ps_cpu_mean_percent':'samples_mac'}
    for key,weight in weights.items():
        total=sum(d[weight] for p,d in parts)
        result[key]=sum(d[key]*d[weight] for p,d in parts)/total if total else 0
    for key in ['linux_cpu_peak_percent_of_all_logical_cpus','cuda_peak_percent','metal_global_peak_percent']:
        result[key]=max(d[key] for p,d in parts)
    for p,d in parts:
        for interface,counts in d['linux_network_mib'].items():
            out=result['linux_network_mib'].setdefault(interface,{'rx_mib':0,'tx_mib':0})
            for key,value in counts.items():out[key]+=value
        for field in ['rpc_graph_executions','metal_gpu_time_delta_counter_units']:
            for key,value in d[field].items():result[field][key]=result[field].get(key,0)+value
    return [p for p,d in parts],result

rows=['# Nano 2台構成の実測結果','',f'更新: {datetime.datetime.now().astimezone().isoformat()}','',
 'Macホストの `llama-server` とLinuxのCUDA・CPU RPCを使用。既存の設定・認証情報・ビルドは保持しています。',
 '同じNano GGUFを使用し、別モデルや外部推論サービスへの切り替えは設定していません。','',
 '## 判定','',
 'Macが推論ホストのまま、同一リクエストでMetal・Linux CUDA・Linux CPUがモデル本体を計算する構成は動作しました。速度はLinux単体を下回り、計画の「5%以上高速化」という採用基準は満たしていません。',
 '短文生成はLinux単体約25 tok/sに対して2台構成約8.2 tok/s、長文生成は約7.3〜7.5 tok/sです。ホストをMacにするという指定を優先し、2台構成を試験用として残します。',
 '常用候補はLinux RPCを4スレッド、コンテキスト65536、既定出力上限32768（--predict）に設定。8スレッドと短文生成速度は同程度でCPU負荷は低下しますが、長文の初回入力処理は約159秒から約237秒へ遅くなります。CPU平均はLinux単体より常に低いわけではなく、1依頼当たりのCPU時間も削減できていません。',
 '分散ではMoEキャッシュを無効にして静的な層分割を使います。既存MoEキャッシュのCPU判定・ホストメモリ前提はRPC CPUと一致せず、4 GiB設定をそのまま移植していません。RPCの低いCUDA稼働率と大きな通信量も確認しました。同じLinux上のCUDA→CPU間の活性値もMacを経由するログがあり、RPC往復の負担があります。各要因の速度寄与を個別に切り分けた比較は未実施です。','',
 '## 同一条件での速度比較','',
 '比較時のコンテキストは両方8192、入力は短文40トークン／長文7954トークン、出力上限128、温度0、seed 42、推論強度low。各組合せを3回測定しました。',
 'プロンプトキャッシュは両方RAM 1024 MiB・ディスク4096 MiBで、専用の別ディレクトリを使用。初回列は `cache_prompt=false`、再利用列は直後の同一入力です。',
 'Linux単体は8スレッド・MoEキャッシュ4096 MiB・キャッシュミスのCPU処理割合0.5。分散は層配置で両GPUとLinux RAMを使い、MoEキャッシュは無効です。このCPU割合はOSのCPU使用率上限ではありません。','',
 '| 構成 | 入力 | キャッシュ | 回数 | TTFT秒 | 入力tok/s | 生成tok/s | 出力tokens | 完了秒 |',
 '|---|---|---|---:|---:|---:|---:|---:|---:|']
summaries={}
for condition,label in [('linux','Linux単体'),('distributed','2台・CPU8'),('distributed4','2台・CPU4')]:
    path,data=benchmark(condition);summaries[condition]={'benchmark':str(path) if path else None,'groups':{}}
    for kind in ['short','long']:
        for cache in ['cold','reuse']:
            group=[x for x in data if x.get('kind')==kind and x.get('cache')==cache and 'error' not in x]
            item={'n':len(group),'ttft_s':median([x.get('ttft_s') for x in group]),
              'prompt_tps':median([(x.get('timings') or {}).get('prompt_per_second') for x in group]),
              'generation_tps':median([(x.get('timings') or {}).get('predicted_per_second') for x in group]),
              'output_tokens':median([(x.get('usage') or {}).get('completion_tokens') for x in group]),'elapsed_s':median([x.get('elapsed_s') for x in group])}
            summaries[condition]['groups'][kind+'-'+cache]=item
            rows.append('| '+ ' | '.join([label,'短文' if kind=='short' else '長文','なし' if cache=='cold' else '再利用',str(item['n']),number(item['ttft_s']),number(item['prompt_tps']),number(item['generation_tps']),number(item['output_tokens'],0),number(item['elapsed_s'])])+' |')
rows+=['','数値は中央値です。TTFTは最初の生成トークンまでで、推論トークンも含みます。再利用時の入力tok/sはキャッシュ後に再計算した4トークンに対する値で、全入力の処理速度ではありません。',
 '比較は計測用ログを有効にした試験構成です。常用設定のコンテキスト・ログ設定は後述の設定ファイルを参照してください。','',
 '## Codexによる編集とテスト','',
 '| 構成 | 成功回数 | 完了時間中央値 | 検証 |','|---|---:|---:|---|']
for condition,label in [('linux','Linux単体'),('distributed','2台・CPU8'),('distributed4','2台・CPU4')]:
    path,data=edit_tests(condition);success=sum(x.get('success',False) for x in data)
    summaries[condition]['codex']={'success':success,'runs':len(data),'elapsed_s_median':median([x['elapsed_s'] for x in data]),'path':str(path) if path else None}
    rows.append(f'| {label} | {success}/{len(data)} | {number(summaries[condition]["codex"]["elapsed_s_median"])}秒 | clamp.py修正、各回6テスト、テストファイル改変検出あり |')
rows+=['','## GPU・CPUと通信量','',
 '| 構成 | Linux CPU平均／最大 | CUDA平均／最大 | Mac GPU全体平均／最大 | Mac llama CPU ps平均 |',
 '|---|---:|---:|---:|---:|']
for condition,label in [('linux','Linux単体'),('distributed','2台・CPU8'),('distributed4','2台・CPU4')]:
    folder,resource=resources(condition);summaries[condition]['resources']=resource
    rows.append('| '+' | '.join([label,
      number(resource.get('linux_cpu_mean_percent_of_all_logical_cpus'))+'% / '+number(resource.get('linux_cpu_peak_percent_of_all_logical_cpus'))+'%',
      number(resource.get('cuda_mean_percent'))+'% / '+number(resource.get('cuda_peak_percent'))+'%',
      number(resource.get('metal_global_mean_percent'))+'% / '+number(resource.get('metal_global_peak_percent'))+'%',
      number(resource.get('mac_llama_ps_cpu_mean_percent'))+'%'])+' |')
rows+=['','Linux CPUは16論理CPU全体を100%としたプロセスCPU時間の差分。Mac CPUはpsの減衰平均値です。GPU使用率は機器全体の値で、Macの画面描画等も含みます。モデル固有のMetal実行時間とRPCグラフ実行回数はJSONに別記しています。','']
for condition,label in [('linux','Linux単体'),('distributed','2台・CPU8'),('distributed4','2台・CPU4')]:
    resource=summaries[condition].get('resources',{})
    rows.append(f'- {label} NIC通信量: `{json.dumps(resource.get("linux_network_mib",{}),ensure_ascii=False)}` MiB。NIC全体のカウンタで、SSH推論だけに限定した値ではありません。')
    if condition=='distributed':rows.append('- 分散のRPC実行回数: `'+json.dumps(resource.get('rpc_graph_executions',{}))+'`')
rows+=['','## 両GPUが計算した証拠','',
 '- 最初の実生成で、Mac llama-serverのMetal累積GPU時間が25,177,666から5,507,616,041へ増加。',
 '- 同じ生成中、Linux CUDA（device 0）とCPU（device 1）のグラフ再実行を各252回記録。',
 '- LinuxのCUDA実負荷、Macのプロセス別Metal実行時間、層の配置を同時に照合。GPUメモリ確保だけで成功判定していません。',
 '- Metal GPUキャプチャ: `logs/metal-first-generation.gputrace`（約19 GiB）。通常起動ではキャプチャを無効にします。',
 '- プロセス別の実行記録: `logs/telemetry-distributed-proof-20261226-080638/`。時計差はLinux側が約58ms先行として記録。','',
 '## 配置と設定','',
 '- 層0〜15: Mac Metal。層16〜26: Linux CUDA。層27〜39: Linux CPU。',
 '- `MTL0` はMac Metal、`RPC0` はLinux CUDA、`RPC1` はLinux CPU。RPC側のデバイス種別表示はCPUもGPU相当として扱うため、Linuxの起動ログと明示指定 `CUDA0,CPU` を照合しています。',
 '- 調整後は出力・最終正規化をMetal、埋め込みをLinux CPUへ配置。モデル本体の重みはMetal約19.75 GiB、CUDA約13.64 GiB、Linux RAM約16.31 GiB。',
 '- 画像プロジェクタはMac CPUで処理。上記の本体重みと別扱いです。',
 '- ソースの基点: `cf11ccf42ac683a251039bb1353d98f52855d5b3`。同一アーカイブのSHA-256: `65998ecf6ef2bba1c6eaa59f275bb3ae1f852abcf1c98754be728fba9603cfcf`。',
 '- 本体と画像用GGUFの両端SHA-256は `state/models-linux.sha256` と `state/models-mac.sha256` に記録し、一致確認済み。',
 '- 現在の配置・コンテキスト・起動引数: `state/distributed.json` と `state/server.json`。','',
 '## 起動・停止・再接続','',
 'Macで実行します。切り替え前にNanoを使用中のCodexを終了してください。','',
 '```bash','/Users/toru/project/llm/start-nano.sh','```','',
 'この1コマンドがLinux RPC・SSHトンネル・Macサーバーを起動し、準備完了まで待ちます。起動済みなら再起動せず終了します。Nano専用Codexは別途 `python3 /Users/toru/project/llm/nano-rpc/scripts/codex-nano.py -C /Users/toru/project/llm` で起動します。',
 '以下の管理コマンドはこのnano-rpcディレクトリで実行します。停止: `python3 scripts/control.py stop`。SSH切断・スリープ後の再初期化は、Codexを終了してから `/Users/toru/project/llm/start-nano.sh --restart` を使用します。',
 '失敗時のLinux通常設定への復旧: `python3 scripts/control.py restore --context 500000`、確認: `python3 scripts/control.py health --timeout 600`。復旧もループバックAPI＋SSHトンネルです。',
 '鍵がSSHエージェントから失われた場合は、本人の端末で `ssh-add ~/.ssh/id_ed25519_nano_linux` を実行します。パスフレーズを設定ファイルへ書く必要はありません。','',
 '## 保存先と未検証項目','',
 '- Mac: このディレクトリの `logs/`、`state/`、専用Codex設定・履歴は `codex-home/`。',
 '- Linux: `/home/toru/project/llm/nano-mac-rpc/logs/`。試験用systemdユーザーサービスは `nano-mac-rpc-rpc.service`、復旧用は `nano-mac-rpc-baseline.service`。',
 '- Nano停止時にCodex本体がエラー終了し、他モデルへ切り替わらないことを確認済み: `state/failclosed-result.json`。',
 '- 専用CodexはResponses API、requires_openai_auth=false、low。認証情報を持ち込まず、外部プラグイン・Web検索・子エージェントを無効化し、OSサンドボックスで外向き接続をループバックに限定。',
 '- MacはWi-Fi。Mac有線接続との比較、実際の32,768トークン連続出力、重い並行ビルド、長時間稼働・実スリープからの復帰は未検証。',
 '- 500,000トークンの分散コンテキストは未検証。比較条件8192と常用条件を混同しないでください。','']
rows+=['## 画像入力','']
for condition,label in [('distributed','2台・CPU8'),('distributed4','2台・CPU4')]:
    validation=ROOT/('state/'+condition+'-validation.json')
    if validation.exists():
        data=json.loads(validation.read_text());summaries[condition]['validation']=data
        for key in ['vision_api','vision_codex']:
            if key in data:rows.append(f'- {label} {key}: {data[key]["text"].strip()} / {number(data[key]["elapsed_s"])}秒 / passed={data[key]["passed"]}')
rows+=['','赤い丸と青い四角の小画像、編集用clamp.pyの小課題での確認です。一般の画像理解や大規模リポジトリ編集の精度を保証する試験ではありません。','']
for filename,label in [('operational-result.json','常用設定と復旧の実機確認'),('one-command-result.json','単一コマンドの実機確認')]:
    path=ROOT/'state'/filename
    if not path.exists():continue
    data=json.loads(path.read_text());summaries[filename]=data
    rows+=['## '+label,'',f'- 状態: `{data.get("status")}`。詳細: `state/{filename}`。']
    if 'linux_recovery' in data:
        recovery=data['linux_recovery'];rows.append(f'- Linux通常パラメータへ実際に復旧し、health確認とテキスト生成に成功。コンテキスト実値 `{recovery["slots_context"]}`（500000指定をパディング）。応答: `{recovery.get("text")}`。')
    if data.get('operational'):
        op=data['operational'];rows.append(f'- Macホストで再起動後: モデル `{op.get("models")}`、コンテキスト `{op.get("slots_context")}`。')
        if op.get('codex_tests'):rows.append('- 常用設定でNano Codexのファイル修正と6件のテストが成功。')
        if op.get('vision_text'):rows.append('- 常用設定の画像応答: '+op['vision_text'])
    if 'restart_elapsed_s' in data:
        rows.append(f'- `/tmp` から単一コマンドでRPC・トンネル・Macを実際に再起動: {number(data["restart_elapsed_s"])}秒。')
    if 'already_ready_elapsed_s' in data:
        rows.append(f'- 起動済みでの再実行: {number(data["already_ready_elapsed_s"])}秒。同じMacサーバーPIDを維持。')
    rows+=['']
audit_path=ROOT/'state/runtime-audit.json'
if audit_path.exists():
    audit=json.loads(audit_path.read_text());summaries['runtime_audit']=str(audit_path)
    rows+=['## 最終稼働点検','',
      '- 点検時刻: '+audit['at'],
      '- Macのllama-server APIは `127.0.0.1:18080`、SSHトンネルは `127.0.0.1:50052`、Linux RPCは `127.0.0.1:50052` で待受。Linuxの8080は停止。',
      '- モデルは `nano-local` のみ、コンテキスト65536。元のLinux起動スクリプト・APIプロキシのSHA-256は作業前と一致。',
      '- Macスワップ: `'+audit['swap']['stdout']+'`。Linux RPCプロセスのSwapは0 kB。',
      '- Mac SSD空き容量は約60 GiB。約19 GiBのMetal GPUキャプチャを証拠として保持しています。',
      '- 機器詳細は `state/mac-hardware-final.json`、API・待受・LinuxメモリとGPUの詳細は `state/runtime-audit.json`。','']
(ROOT/'RESULTS.md').write_text('\n'.join(rows)+'\n')
(ROOT/'state/comparison-summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2)+'\n')
print(ROOT/'RESULTS.md')
