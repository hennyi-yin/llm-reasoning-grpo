from audit28 import *
B=json.load(open('blind.json'))
for j in range(int(sys.argv[1]),min(len(B),int(sys.argv[2]))):
 a,t,q,f,g,s=B[j];print(j,q,f+'='+g)
 if len(sys.argv)>3:print(s[:int(sys.argv[3])]);continue
 s=re.sub(r'\s+',' ',s.replace('\\times','*').replace('\\div','/').replace('\\',''))
 print(s[:460] if len(s)<461 else s[:310]+' ... '+s[-132:])