from common import *
blind=json.load(open('blind.json'))[0]
for j in map(int,sys.argv[1:]):
 _,i,q,g,n,sc,s=blind[j];s=re.sub(r'\s+',' ',s.replace('\\times','*').replace('\\div','/').replace('\\',''));print('@',j,i,g,n,sc,s if len(s)<310 else s[:120]+'...'+s[-165:])