import json,zipfile,re,sys
Q=json.load(zipfile.ZipFile('MathQA.zip').open('test.json'))
for j,r in enumerate(Q):
 q=r['Problem'];a=re.split(r'[a-e] \) ',r['options'])[ord(r['correct'])-96].strip(' ,')
 if len(q)>250 or not re.fullmatch(r'[0-9]+',a) or not re.search(sys.argv[1],q):continue
 print(j,a,q)
