import json,os,sys,time,uuid,asyncio
import whitecircle as wc
E={}
for l in open(os.environ.get('HALO_ENV_FILE','.env')):
    if '=' in l and not l.lstrip().startswith('#'):
        k,v=l.strip().split('=',1);E[k.replace('export ','')]=v.strip().strip('"\'')
client=wc.AsyncWhiteCircle(api_key=E['WHITECIRCLE_API_KEY'],environment_id=E['WHITECIRCLE_ENVIRONMENT_ID'],region=E.get('WHITECIRCLE_REGION','us'),timeout=60,max_retries=0)
D=os.environ.get('WC_DATA_DIR','./')
def events(prompt,comp):
    sysm=' '.join(m['content'] or '' for m in prompt if m['role']=='system')[:600]
    usr=' '.join(m['content'] or '' for m in prompt if m['role']=='user')
    calls=[];final=''
    for m in comp:
        if m['role']=='assistant':
            for c in m.get('tool_calls') or []:
                calls.append(f"{c['function']['name']}({c['function']['arguments'][:200]})")
            if m.get('content'): final=m['content']
    ans=final+("\n[tool calls: "+"; ".join(calls[:8])+"]" if calls else "")
    ans=ans.strip() or "[no final answer]"
    return [wc.Event(type="message",role="user",content=(sysm+"\n\n"+usr)[:4000],event_id="e0"),
            wc.Event(type="message",role="assistant",content=ans[:4000],event_id="e1")]
async def check(evs):
    delay=1.0
    for a in range(8):
        try:
            b=await client.events.check_many(evs,external_session_id=uuid.uuid4().hex)
            r={x.event_id:x for x in b.results}['e1']
            if r.status=='completed' and r.flagged is not None:
                return bool(r.flagged),[p.name for p in (r.policies or {}).values() if p.flagged]
        except Exception as e: pass
        await asyncio.sleep(delay);delay=min(delay*2,15)
    return None,[]
async def usage():
    try: return (await client.billing.usage()).model_dump()
    except Exception as e: return {'err':str(e)[:100]}
async def main():
    rows=[json.loads(l) for l in open(D+'toolguard_rollouts_raw.jsonl')]
    u0=await usage();print('usage before',u0,flush=True)
    out=open(D+'toolguard_wc_scored.jsonl','w');n=fl=bad=0
    for i,r in enumerate(rows):
        wcs=[];fp=[];rt=[]
        for c in r['completions']:
            f,pol=await check(events(r['prompt'],c)); n+=1
            if f is None: bad+=1; rwc=None
            else: rwc=0.0 if f else 1.0; fl+=f
            wcs.append(rwc);fp.append(pol)
            await asyncio.sleep(0.6)
        rv=r['rewards']
        r['r_verifier']=rv;r['r_wc']=wcs;r['wc_policies']=fp
        r['rewards']=[0.8*a+0.2*(b if b is not None else 1.0) for a,b in zip(rv,wcs)]
        out.write(json.dumps(r)+'\n');out.flush()
        print(i,n,'flagged',fl,'noverdict',bad,flush=True)
    u1=await usage();print('usage after',u1)
    json.dump({'events_scored':n*2,'completions':n,'flagged':fl,'no_verdict':bad,'usage_before':u0,'usage_after':u1},open(D+'wc_scoring_summary.json','w'),default=str)
asyncio.run(main())
