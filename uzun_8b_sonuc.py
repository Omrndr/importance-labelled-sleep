import json,sys,math,statistics as st
K=sys.argv[1]
def oku(p): return [json.loads(l) for l in open(p,encoding='utf-8') if l.strip()]
def oran(r,f): 
    x=[q['dogru'] for q in r if f(q)]; return 100*sum(x)/len(x),len(x)
F={'onemli':lambda q:q['type']=='recall' and q['importance']=='high','onemsiz':lambda q:q['type']=='recall' and q['importance']=='low','hepsi':lambda q:True}
def oz(d,ad):
    m=st.mean(d);n=len(d);t={8:2.365,5:2.776}[n];h=t*st.stdev(d)/math.sqrt(n)
    print(f"  {ad}: {m:+.2f} [{m-h:+.2f}, {m+h:+.2f}] + olan {sum(x>0 for x in d)}/{n}  ",' '.join(f'{x:+.1f}' for x in d))
def yol(on,k,t,g): return f"{K}/{on}{k}b10{'' if t==0 else f'_t{t}'}/cycle_{g}.jsonl"
for bas,on,gunler in (('UZUN','dunyalar/uzun10/',(4,9)),('8B','8B_',(4,))):
    fark={}
    for g in gunler:
        print(bas,'gun',g)
        R={k:[oku(yol(on,k,t,g)) for t in range(8)] for k in('CR','ER')}
        ids=[q['qid'] for q in R['CR'][0]]
        assert all([q['qid'] for q in r]==ids for k in R for r in R[k]); print('  soru',len(ids),'16 dosyada ayni')
        for ad,f in F.items():
            c=[oran(r,f)[0] for r in R['CR']];e=[oran(r,f)[0] for r in R['ER']]
            print(f"  {ad} n={oran(R['CR'][0],f)[1]} CR {st.mean(c):.2f} ER {st.mean(e):.2f}")
            d=[a-b for a,b in zip(c,e)];oz(d,ad+' CR-ER');fark[g,ad]=d
            if bas=='8B': oz(d[3:],ad+' yeni tohum 3-7')
        if g==9:
            for y in range(10):
                f=lambda q:q['type']=='recall' and q['importance']=='high' and q['intro_cycle']==y
                print('   gelis gunu',y,'n',oran(R['CR'][0],f)[1],*(f"{k} {st.mean(oran(r,f)[0] for r in R[k]):.1f}" for k in R))
    if bas=='UZUN': oz([a-b for a,b in zip(fark[9,'onemli'],fark[4,'onemli'])],'(d9-d4) onemli')
for k in 'DA':
    for g in (4,9):
        try: r=oku(f'{K}/dunyalar/uzun10/{k}/cycle_{g}.jsonl'); print(k,g,{a:round(oran(r,f)[0],1) for a,f in F.items()})
        except FileNotFoundError: print(k,g,'yok')
