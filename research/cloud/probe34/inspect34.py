from common import *
V=json.load(open('scores2.json'));D=read('old')[0];H={x['id']:x for x in Q}
for f in [11,15,18,23]:
 L=[i for i in sorted(H) if int(i[:2])==f and i[-1] in '23' and not V['old'][i][0]]
 for i in L[:1]+L[-1:]:print(i,H[i]['question'],H[i]['gold'],D[i]['text'][:440])
