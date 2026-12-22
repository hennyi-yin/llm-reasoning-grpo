import xml.etree.ElementTree as et,re
for e in et.parse('ASDiv.xml').iter('Problem'):
 s=e.findtext('Body') or '';f=e.findtext('Formula') or ''
 if len(re.findall(r'\d+',s))>=4 and len(s)<265 and len(re.findall('[*/+-]',f))>=3:
  print(e.get('ID')[-4:],s,e.findtext('Question'),f)
