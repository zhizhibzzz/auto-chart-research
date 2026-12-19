from skeleton import D,PROFILES,select,process,analyze,describe,checksum,np,sf,sys,csv,json
import itertools,subprocess,unittest
class Test(unittest.TestCase):
    def test_exhaustive(self):
        ts=[0,65,85,165,230,280,405,490,670]
        w=[1,3,1,4,2,8,2,1,7]
        paths=select(ts,w,16000,16000)
        for m,z in paths.items():
            prev=list(range(len(ts)))
            for profile in ['dense','standard','light']:
                n,gap=PROFILES[profile]
                candidates=range(len(ts)) if m=='independent' else prev
                best=max((k,sum(w[i] for i in inds)) for k in range(n+1) for inds in itertools.combinations(candidates,k)
                         if all(ts[b]-ts[a]>=gap for a,b in zip(inds,inds[1:])))
                prev=z[profile]
                self.assertEqual(best,(len(prev),sum(w[i] for i in prev)))
    def test_shortfall(self):
        a=select([0,70,140],[1,1,1],32000,16000)
        self.assertEqual(len(a['nested']['light']),1)
        self.assertEqual(a['independent']['dense'].tolist(),[0,1,2])
        self.assertEqual(a['nested']['light'].tolist(),[0])
    def test_invalid(self):
        for x in [np.zeros((40000,1)),np.zeros((40000,2)),np.ones((200,2)),np.full((40000,2),np.nan)]:
            with self.assertRaises(ValueError): analyze(x,16000)
        with self.assertRaises(ValueError): select([0,0],[1,1],32000,16000)
    def test_subset_guard(self):
        with self.assertRaises(ValueError): describe({'nested':dict(light=[200],standard=[10],dense=[10])},32000,16000)
    def test_cli(self):
        from tempfile import mkdtemp
        from pathlib import Path
        folder=Path(mkdtemp(prefix='auto-skeleton-141-'))
        print('preserved fixture',folder)
        wav=folder/'study.wav'
        t=np.arange(16*4000)/16000
        pulse=(t%.25)
        a=np.sin(2*np.pi*(220+110*(np.floor(4*t)%3))*t)*np.exp(-pulse*16)
        b=np.random.default_rng(141).normal(size=len(t))*np.exp(-pulse*80)
        sf.write(wav,np.column_stack((a+.2*b,.5*a-.2*b))*.4,16000,subtype='FLOAT')
        old=checksum(wav.read_bytes())
        dest=folder/'prediction'
        cmd=[sys.executable,'-B',str(D/'skeleton.py'),str(wav),str(dest)]
        p=subprocess.run(cmd,capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        x,sr=sf.read(wav,dtype='float32')
        _,_,_,paths=analyze(x,sr)
        self.assertEqual(json.loads(p.stdout)['profiles'],describe(paths,len(x),sr))
        rows=list(csv.DictReader((dest/'onsets.csv').read_text().splitlines()))
        for name,profiles in paths.items():
            for key,seq in profiles.items():
                self.assertEqual([int(r['onset_ms']) for r in rows if int(r[name+'_'+key])],seq)
        hashes={f:checksum(f.read_bytes()) for f in dest.iterdir()}
        with self.assertRaises(FileExistsError): process(wav,dest)
        self.assertEqual(hashes,{f:checksum(f.read_bytes()) for f in dest.iterdir()})
        self.assertEqual(old,checksum(wav.read_bytes()))
