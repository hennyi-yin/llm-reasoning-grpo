import re,json,xml.etree.ElementTree as E
seen={l[0] for l in json.load(open("clean28.json"))}
for r in E.parse('ASDiv.xml').findall('.//Problem'):
 i=r.get('ID');b=r.findtext('Body');q=r.findtext('Question');f=r.findtext('Formula') or ''
 if i in seen or len(re.findall(r'\d+',b))!=2 or len(b)>150 or re.search(r'\d',q):continue
 if re.fullmatch(r'\d+[-+*/]\d+=\d+',f.strip()):print(i[6:],b,'|',q,f)
