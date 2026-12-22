from check3 import *
def ok(arm,mode):return measure_output('svamp',mode+'_'+arm)[1]
a,b,c,d=ok('main','plain'),ok('main','ask'),ok('direct','plain'),ok('direct','ask')
rows=list(csv.DictReader(open('gcp-results/svamp_patterns.csv')))
output={}
for key,mask in [('all',np.ones(len(a),bool)),('extra',np.array([r['extra']=='1' and r['ops']=='1' and r['missing']=='0' for r in rows]))]:
    output[key]=dict(original_gap=compare(c[mask],a[mask]),new_gap=compare(d[mask],b[mask]),main_ask_vs_direct=compare(b[mask],c[mask]),interaction=compare((b-a)[mask],(d-c)[mask]))
(root/'interaction.json').write_text(json.dumps(output,indent=2))
print(output)
