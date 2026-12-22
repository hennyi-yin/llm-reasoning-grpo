import json,sys,re
for j,(a,t,q,f,g,s) in enumerate(json.load(open('blind.json'))):
 if not int(sys.argv[1])<=j<int(sys.argv[2]):continue
 s=re.sub(r'\s+',' ',s.replace('\\times','*').replace('\\div','/').replace('\\',''))
 print('@'+str(j),q,f+'='+g,'|',s if len(s)<260 else s[:123]+'...'+s[-120:])