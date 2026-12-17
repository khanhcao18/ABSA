"""Check that report tables retain the verified PDF's experimental numbers."""
from pathlib import Path
import re,json,hashlib
from decimal import Decimal
from pypdf import PdfReader
import pdfplumber
ROOT=Path(__file__).resolve().parent
SOURCE=Path('/Users/khanhcao/github/ABSA/docs/output/pdf/ABSA_report_revised_v2.pdf')
tex=(ROOT/'ABSA_report.tex').read_text()
number=re.compile(r'(?<![A-Za-z])[-+−]?\d[\d,]*(?:\.\d+)?')
def nums(s):
 return [str(Decimal(v.replace(',','').replace('−','-'))) for v in number.findall(s)]
new_tables=[]
for table in re.findall(r'\\begin\{table\}.*?\\end\{table\}',tex,re.S):
 if '\\begin{tabularx}' in table:continue
 body=table.split('\\midrule',1)[1].split('\\bottomrule',1)[0]
 new_tables.append([nums(row) for row in body.split('\\\\') if nums(row)])
# Pick only data rows, identified by their expected numbers of numeric entries.
locations=[(2,1,8),(5,3,4),(5,4,3),(6,5,4),(6,6,5),(7,7,4),(8,8,9),(8,9,4),(8,10,4)]
old={}
with pdfplumber.open(SOURCE) as d:
 for page_idx,tab,ncol in locations:
  lines=d.pages[page_idx].extract_text_lines()
  caption=next(x['top'] for x in lines if x['text'].startswith(f'Table {tab}:'))
  previous=max([x['bottom'] for x in lines if x['text'].startswith('Table ') and x['top']<caption],default=0)
  data=[]
  for x in lines:
   if not previous<x['top']<caption:continue
   text=x['text']
   if not re.match(r'^(?:BATTERY|CAMERA|DESIGN|FEATURES|GENERAL|PERFORMANCE|PRICE|SCREEN|SER&ACC|STORAGE|Total|SVM|LSTM|Joint|PhoBERT|BamiBERT|A:|B:|C:)',text):continue
   ns=nums(text)
   if len(ns)==ncol:data.append(ns)
  old[tab]=data
mapping=[1,3,4,5,6,7,8,9,10]
checks={}
for table,new in zip(mapping,new_tables):
 assert new==old[table],f'Table {table} mismatch:\nnew {new}\nold {old[table]}'
 checks[table]={'rows':len(new),'numeric_cells':sum(map(len,new)),'matches_previous_report':True}
r=PdfReader(ROOT/'ABSA_report.pdf');full='\n'.join(p.extract_text() or '' for p in r.pages)
for phrase in ['earlier group','earlier project','earlier report','Phung Gia Huy','phunggiahuy159','test leakage','Not provided','Member Contributions','The implementation has no convolution','exact training membership','reconstructable','Alternate diagnostic']:
 assert phrase.casefold() not in full.casefold(),phrase
for sid in ['202516572','202516589','202516631','202516579','202516590']:assert sid in full,sid
assert 'Neither transformer ever predicts' in full
assert 'SC Gold macro-F1' in full
assert '−0.02' in full,'Expected mathematical minus sign'
assert 'Citation' not in (ROOT/'ABSA_report.log').read_text()
assert 'Overfull' not in (ROOT/'ABSA_report.log').read_text()
assert 'undefined' not in (ROOT/'ABSA_report.log').read_text()
assert len(re.findall(r'\\bibitem',tex))==19
assert '\\cite{kingma2015}' in tex
assert not re.search(r'(?<!Gold )SC macro-F1',tex)
bibkeys=set(re.findall(r'\\bibitem\{([^}]+)\}',tex))
cited=set(k for batch in re.findall(r'\\cite\{([^}]+)\}',tex) for k in batch.split(','))
assert cited==bibkeys,(cited-bibkeys,bibkeys-cited)
assert not re.search(r'\btransformer\b',tex) is None
missing=[]
for i,p in enumerate(r.pages):
 for ref in p.get('/Annots',[]):
  dest=str(ref.get_object().get('/A',{}).get('/D',''))
  if dest.startswith('cite.') and dest not in r.named_destinations:missing.append((i+1,dest))
assert not missing,missing
out={'pages':len(r.pages),'tables':checks,'all_19_references_cited':True,'citation_destinations_valid':True,'student_ids_verified':True,'contributions_section_omitted_as_requested':True,'forbidden_wording_absent':True,'sha256':hashlib.sha256((ROOT/'ABSA_report.pdf').read_bytes()).hexdigest()}
(ROOT/'verification.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
