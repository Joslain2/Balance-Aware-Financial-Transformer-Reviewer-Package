"""Paper tables and display helpers. All analysis inputs are local and frozen."""
from pathlib import Path
from html import escape
import json, re, shutil, tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, HTML, Markdown
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Table, TableStyle, Paragraph
import pymupdf
from compute_results import MODELS
from paper_plots import plot_ablation, plot_efficiency

MODEL_NAMES=['GBDT','GRU','Transformer','Time-aware','BAFT latent','BAFT accounting','BAFT full']
GREEN='#e2f1ea'
CAPTIONS={
'table1':('Table 1.','Chronological partitions of the Gold-target sequences. User counts are distinct within each partition and are not additive.'),
'table2':('Table 2.','Neural settings. Attention and feed-forward settings apply to Transformers; the GRU uses one layer of width 48.'),
'table3':('Table 3.','Test prediction and affordability after validation-selected feasibility gating. Percentages are mean ± sample SD over five seeds; bold marks the best mean.'),
'table4':('Table 4.','Native and projected financial outputs, with native latent stability. Service selection uses validation-selected feasibility gates. Native balances are uncorrected model outputs; projected balances are replaced by their accounting-implied values. Results are mean ± sample SD over five seeds; bold marks the lowest mean.'),
'table5':('Table 5.','Paired effects: BAFT full minus Transformer.'),
'table6':('Table 6.','How often accounting mismatches exceed the study’s tolerance and how large they are, for the service selected by each model. Results use the original predicted balances, before automatic accounting correction. All values are averaged over five training runs; percentiles are calculated separately for each run before averaging. Mismatch sizes use the dataset’s monetary units.'),
'table7':('Table 7.','Financial checks for candidates other than the observed service, before automatic balance correction. Values are means over five training runs. All nine non-target candidates per history are equally weighted. Unaffordable rates use all non-target candidates as the denominator; predicted credits are treated as feasible.'),
'table8':('Table 8.','Accounting mismatches for selected services predicted as debits, before automatic balance correction. Positive and negative mismatches exceed the study’s tolerance. Values are means over five training runs. Each model’s predicted-debit group may contain different test examples. Signed means are in dataset units.'),
'inference':('','')}
NOTES={
'table3':'GBDT: Aggregate GBDT; Time-aware: Time-aware Transformer. Higher is preferred except ECE. Green: a BAFT mean better than Transformer; descriptive, not a significance claim.',
'table4':'Green: a BAFT mean lower than Transformer in the same column (descriptive). Projection changes only balance and zeroes operational residual for all models. GBDT latent acceleration is undefined (n/a).',
'table5':'Green rows: favorable BAFT effects with Holm-adjusted p < 0.05 and 95% CI excluding zero. Accuracy/FVA use percentage points. Holm covers six endpoints, including bound excess; Cohen’s d_z is the mean BAFT-minus-Transformer difference across five paired training seeds divided by the sample standard deviation of those differences. It is calculated across training runs, rather than across users.',
'inference':'Recorded inference times on an AMD EPYC 9V74 CPU using eight threads and batch size one. Each run used 256 examples, one warm-up and five timed repeats. Values are medians across five seeds of the per-seed median repeat times per example.'}

def _numbers(text):
    return [float(x.replace('−','-')) for x in re.findall(r'[-−+]?\d+\.\d+',str(text))]

def build_tables(results, partitions, settings, paired):
    """Format freshly computed DataFrames. Paper values are never read here."""
    specs={}
    def add(name,headers,rows,blue=False):
        specs[name]={'headers':headers,'rows':rows,'blue':blue,'bold':[], 'green':[]}
    d=partitions
    add('table1',list(d.columns),[[r.Partition,f'{r.Sequences:,}',f'{r.Users:,}'] for r in d.itertuples()])
    assert dict(zip(['train','validation','test'],d.Sequences))==results['meta']['split_counts_gold']
    s=settings
    def power(v):
        exponent=int(np.floor(np.log10(v)));coefficient=v/10**exponent
        power='10'+str(exponent).translate(str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
        return power if np.isclose(coefficient,1) else f'{coefficient:g} × {power}'
    add('table2',['Setting','Value'],[
        ['History / hidden width / layers',f'{s["history_length"]} / {s["d_model"]} / {s["layers"]}'],
        ['Attention heads / feed-forward width / dropout',f'{s["heads"]} / {s["feed_forward_width"]} / {s["dropout"]:.2f}'],
        ['Optimizer / learning rate / weight decay',f'{s["optimizer"]} / {power(s["learning_rate"])} / {power(s["weight_decay"])}'],
        ['Adam (β₁, β₂) / ε',f'({s["betas"][0]}, {s["betas"][1]}) / {power(s["epsilon"])}'],
        ['Batch size / epochs / gradient-norm clipping',f'{s["batch_size"]} / {s["max_epochs"]} / {s["gradient_clip"]:.1f}'],
        ['Service-label smoothing / independent seeds',f'{s["label_smoothing"]:.2f} / {results["frozen"].seed.nunique()}']])
    frozen=results['frozen']
    agg=frozen.groupby(['model','condition','metric']).value.agg(['mean','std'])
    def pm(m,condition,metric,scale=1):
        v=agg.loc[(m,condition,metric)]*scale
        return f'{v["mean"]:.2f} ± {v["std"]:.2f}'
    prediction_metrics=['accuracy','macro_f1','top3','predicted_feasible_rate','financially_valid_accuracy','ece']
    rows=[[label]+[pm(m,'validation_gate_native',key,100) for key in prediction_metrics]
          for m,label in zip(MODELS,MODEL_NAMES)]
    add('table3',['Model','Accuracy','Macro-F1','Top-3','Feasible','FVA','ECE'],rows)
    for col in range(1,7):
        values=[_numbers(row[col])[0] for row in rows]
        best=int(np.argmin(values) if col==6 else np.argmax(values))
        specs['table3']['bold'].append([best,col])
    for row in range(4,7):
        for col in range(1,7):
            better=_numbers(rows[row][col])[0]<_numbers(rows[2][col])[0] if col==6 else _numbers(rows[row][col])[0]>_numbers(rows[2][col])[0]
            if better:specs['table3']['green'].append([row,col])
    rows=[]
    for m,label in zip(MODELS,MODEL_NAMES):
        rows.append([label,pm(m,'validation_gate_native','balance_mae'),
          pm(m,'validation_gate_hard_projection','balance_mae'),
          pm(m,'validation_gate_native','operational_accounting_residual_mae'),
          'n/a' if m=='aggregate_gbdt' else pm(m,'latent_native','latent_acceleration_mse')])
    add('table4',['Model','Balance MAE\nnative','Balance MAE\nprojected','Residual MAE\nnative','Latent accel.\nMSE'],rows)
    for col in range(1,5):
        eligible=[(i,_numbers(row[col])[0]) for i,row in enumerate(rows) if row[col]!='n/a']
        specs['table4']['bold'].append([min(eligible,key=lambda pair:pair[1])[0],col])
        for row in range(4,7):
            if _numbers(rows[row][col])[0]<_numbers(rows[2][col])[0]:specs['table4']['green'].append([row,col])
    metrics=['accuracy','financially_valid_accuracy','operational_accounting_residual_mae','balance_mae','latent_acceleration_mse']
    labels=['Accuracy','FVA','Residual MAE','Balance MAE','Latent accel. MSE']
    rows=[];significant=[]
    for i,(metric,label) in enumerate(zip(metrics,labels)):
        row=paired.set_index('metric').loc[metric]
        scale=100 if i<2 else 1;digits=3 if i<2 else 2
        delta=row.difference*scale;lower=row.ci_lower*scale;upper=row.ci_upper*scale
        rows.append([label,f'{delta:+.{digits}f}',f'[{lower:.{digits}f}, {upper:.{digits}f}]',
                     f'{row.cohen_dz:.2f}',f'{row.p_adjusted:.3f}' if row.p_adjusted>=.01 else f'{row.p_adjusted:.4f}'])
        if row.p_adjusted<.05 and (lower>0 if i<2 else upper<0):significant.append(i)
    add('table5',['Endpoint','Δ','User-clustered 95% CI','d_z','Adjusted p'],rows)
    specs['table5']['green']=[[i,j] for i in significant for j in range(5)]
    specs['table5']['bold']=[[i,j] for i in significant for j in [0,1,2,4]]
    def comparison(name,frame,scope_column,scope,metrics):
        g=frame[frame[scope_column]==scope].set_index('model')
        add(name,['Measure','Transformer','BAFT full'],[
            [label,f'{g.loc["transformer",key+"_mean"]:.2f}',f'{g.loc["baft_full",key+"_mean"]:.2f}']
            for key,label in metrics],blue=True)
    comparison('table6',results['financial'],'scope','selected',[
      ('accounting_violation_pct','Violations (%)'),('residual_mae','Residual MAE'),
      ('abs_residual_p95','95th percentile'),('abs_residual_p99','99th percentile')])
    comparison('table7',results['financial'],'scope','non_target',[
      ('residual_mae','Accounting residual MAE'),('unaffordable_pct','Unaffordable candidates (%)')])
    comparison('table8',results['signed'],'subgroup','predicted_debits',[
      ('positive_beyond_tol_pct','Positive violations (%)'),('negative_beyond_tol_pct','Negative violations (%)'),
      ('within_tol_pct','Within tolerance (%)'),('signed_mean','Mean signed mismatch')])
    names=dict(zip(MODELS,MODEL_NAMES))
    add('inference',['Model','Parameters','Time per example (ms)'],[
        [names[r.model],f'{r.parameters:,}',f'{r.pipeline_ms_median:.3f}']
        for r in results['cost'].itertuples()],blue=True)
    return specs

def _markup(text):
    return escape(str(text)).replace('\n','<br/>').replace('10⁻⁴','10<super>-4</super>').replace('10⁻⁸','10<super>-8</super>').replace('β₁','β<sub>1</sub>').replace('β₂','β<sub>2</sub>').replace('d_z','d<sub>z</sub>')

def _tex_text(text):
    s=str(text).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_')
    for old,new in [('±',r'\(\pm\)'),('×',r'\(\times\)'),('−','-'),
                    ('10⁻⁴',r'\(10^{-4}\)'),('10⁻⁸',r'\(10^{-8}\)'),
                    ('β₁',r'\(\beta_1\)'),('β₂',r'\(\beta_2\)'),
                    ('ε',r'\(\varepsilon\)'),('Δ',r'\(\Delta\)'),('d\\_z',r'\(d_z\)')]:
        s=s.replace(old,new)
    if '\n' in s:s=r'\shortstack{'+s.replace('\n',r'\\')+'}'
    return s

def _save_latex(name, spec, values, row_maps, header_rows, folder):
    # The TeX preserves the two panels, bold cells, green shading and blue text too.
    green={tuple(v) for v in spec['green']};bold={tuple(v) for v in spec['bold']}
    lines=[r'% Preamble: \usepackage{booktabs,graphicx}',
           r'% Preamble: \usepackage[table]{xcolor}',r'\begin{table}[htbp]',r'\centering',r'\begingroup',
           r'\definecolor{paperGreen}{HTML}{E2F1EA}']
    if spec['blue']:lines.extend([r'\color{blue}',r'\arrayrulecolor{blue}'])
    if CAPTIONS[name][1]:lines.append(r'\caption{'+_tex_text(CAPTIONS[name][1])+'}')
    lines.extend([r'\small',r'\setlength{\tabcolsep}{4pt}',
                  r'\begin{tabular}{'+'l'+('l' if name=='table2' else 'r')*(len(values[0])-1)+'}',r'\toprule'])
    for i,row in enumerate(values):
        if i in header_rows and i:lines.append(r'\midrule')
        cells=[]
        for j,item in enumerate(row):
            original=None if row_maps[i] is None else row_maps[i][j]
            s=_tex_text(item)
            if original in bold:s=r'\textbf{'+s+'}'
            if original in green:s=r'\cellcolor{paperGreen}'+s
            cells.append(s)
        lines.append(' & '.join(cells)+r' \\')
        if i in header_rows:lines.append(r'\midrule')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    if name in NOTES:lines.append(r'\par\smallskip\footnotesize '+_tex_text(NOTES[name]))
    lines.extend([r'\endgroup',r'\end{table}'])
    (folder/(name+'.tex')).write_text('\n'.join(lines),encoding='utf-8')

def show_table(name, tables, output_folder):
    """Render a paper-style serif table and export its PDF, PNG, CSV and LaTeX."""
    spec=tables[name];folder=Path(output_folder)/'tables';folder.mkdir(parents=True,exist_ok=True)
    ink=colors.blue if spec['blue'] else colors.black
    style=ParagraphStyle('body',fontName='Times-Roman',fontSize=9,leading=10.2,textColor=ink)
    capstyle=ParagraphStyle('caption',fontName='Times-Roman',fontSize=8,leading=10,textColor=ink)
    green={tuple(v) for v in spec['green']};bold={tuple(v) for v in spec['bold']}
    row_maps=[]
    if name=='table3':
        values=[]
        for cols in [[0,1,2,3],[0,4,5,6]]:
            values.append([spec['headers'][c] for c in cols]);row_maps.append(None)
            for i,row in enumerate(spec['rows']):
                values.append([row[c] for c in cols]);row_maps.append([(i,c) for c in cols])
        header_rows=[0,8]
    else:
        values=[spec['headers']]+spec['rows'];header_rows=[0]
        row_maps=[None]+[[(i,c) for c in range(len(spec['headers']))] for i in range(len(spec['rows']))]
    paras=[];formats=[]
    for i,row in enumerate(values):
        out=[]
        for j,text in enumerate(row):
            original=None if row_maps[i] is None else row_maps[i][j]
            txt=_markup(text)
            if original in bold:txt='<b>'+txt+'</b>'
            local=ParagraphStyle(f'cell-{i}-{j}',parent=style,alignment=0 if j==0 else 2)
            if name=='table2':local.alignment=0
            out.append(Paragraph(txt,local))
            if original in green:formats.append(('BACKGROUND',(j,i),(j,i),colors.HexColor(GREEN)))
        paras.append(out)
    # Fixed paper-like widths; all sizes are PDF points, and the notebook scales the image.
    widths={'table1':[55,45,37],'table2':[205,135],'table3':[77,68,68,68],
            'table4':[80,71,71,71,72],'table5':[87,44,117,38,56],
            'table6':[105,71,62],'table7':[183,70,66],'table8':[162,70,65],
            'inference':[94,66,116]}[name]
    ts=[('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),3),
        ('RIGHTPADDING',(0,0),(-1,-1),3),('TOPPADDING',(0,0),(-1,-1),1.6),
        ('BOTTOMPADDING',(0,0),(-1,-1),1.6),('LINEABOVE',(0,0),(-1,0),.65,ink),
        ('LINEBELOW',(0,-1),(-1,-1),.65,ink)]
    for row in header_rows:
        ts += [('LINEBELOW',(0,row),(-1,row),.45,ink),('TOPPADDING',(0,row),(-1,row),3),('BOTTOMPADDING',(0,row),(-1,row),3)]
        if row:ts.append(('LINEABOVE',(0,row),(-1,row),.65,ink))
    table=Table(paras,colWidths=widths);table.setStyle(TableStyle(ts+formats))
    page_width=max(390,sum(widths)+24);text_width=page_width-24
    label,caption=CAPTIONS[name]
    cap=Paragraph(('<b>'+label+'</b> '+_markup(caption)).strip(),capstyle) if caption else None
    note=Paragraph(_markup(NOTES[name]),capstyle) if name in NOTES else None
    _,th=table.wrap(text_width,1000)
    ch=cap.wrap(text_width,1000)[1] if cap else 0
    nh=note.wrap(text_width,1000)[1] if note else 0
    total=th+ch+nh+30+(8 if cap else 0)+(8 if note else 0)
    file=folder/(name+'.pdf');c=canvas.Canvas(str(file),pagesize=(page_width,total))
    c.setTitle((label+' '+caption).strip() or 'Model size and recorded inference time')
    y=total-12
    if cap:cap.drawOn(c,12,y-ch);y-=ch+8
    table.drawOn(c,(page_width-sum(widths))/2,y-th);y-=th
    if note:note.drawOn(c,12,y-8-nh)
    c.save()
    with pymupdf.open(file) as doc:doc[0].get_pixmap(matrix=pymupdf.Matrix(2.5,2.5)).save(folder/(name+'.png'))
    df=pd.DataFrame(spec['rows'],columns=spec['headers'])
    df.to_csv(folder/(name+'.csv'),index=False)
    _save_latex(name,spec,values,row_maps,header_rows,folder)
    html=table_html(name,spec,values,row_maps,header_rows)
    (folder/(name+'.html')).write_text(html,encoding='utf-8')
    display(HTML(html))



def table_html(name,spec,values,row_maps,header_rows):
    """A live HTML table from Python values, with the same layout as the paper."""
    colour='#0000ff' if spec['blue'] else '#000000'
    green={tuple(c) for c in spec['green']};bold={tuple(c) for c in spec['bold']}
    label,caption=CAPTIONS[name]
    html=[f'<div style="background:white;color:{colour};font-family:Times New Roman,serif;padding:14px;max-width:900px;line-height:1.25">']
    if caption:html.append(f'<div style="font-size:14px;margin-bottom:8px"><b>{escape(label)}</b> {escape(caption)}</div>')
    html.append(f'<table style="margin:auto;border-collapse:collapse;border-top:1px solid {colour};border-bottom:1px solid {colour};font-size:16px;color:{colour};background:white">')
    for i,row in enumerate(values):
        edge=f'border-bottom:1px solid {colour};'+(f'border-top:1px solid {colour};' if i else '') if i in header_rows else ''
        html.append(f'<tr style="{edge}background:white">')
        for j,value in enumerate(row):
            key=None if row_maps[i] is None else row_maps[i][j]
            bg=GREEN if key in green else 'white'
            weight='bold' if key in bold else 'normal'
            align='left' if j==0 or name=='table2' else 'right'
            text=escape(str(value)).replace('\n','<br>')
            html.append(f'<td style="padding:3px 7px;text-align:{align};font-weight:{weight};background:{bg};color:{colour};border:0">{text}</td>')
        html.append('</tr>')
    html.append('</table>')
    if name in NOTES:html.append(f'<p style="font-size:13px;margin-top:8px">{escape(NOTES[name])}</p>')
    html.append('</div>')
    return ''.join(html)

def compare_with_paper(tables,reference_folder,output_folder):
    """Read the PDF transcription only after computing the results; never overwrite a result."""
    paper=json.loads((Path(reference_folder)/'paper_values.json').read_text())
    differences=[]
    for table in ['table3','table4','table5','table6','table7','table8']:
        for i,row in enumerate(tables[table]['rows']):
            actual=_numbers(' '.join(row[1:]));expected=[float(v.replace('−','-')) for v in paper[table][i]]
            assert len(actual)==len(expected),(table,i)
            for j,(a,b) in enumerate(zip(actual,expected)):
                if not np.isclose(a,b,atol=1e-10,rtol=0):
                    differences.append({'Table':table,'Row':row[0],'Numeric entry':j+1,'Python result':a,'Paper':b})
    for table in ['table1','inference']:
        for actual,expected in zip(tables[table]['rows'],paper[table]):
            if actual!=expected:raise ValueError(f'Unexpected {table} difference: {actual} vs {expected}')
    df=pd.DataFrame(differences,columns=['Table','Row','Numeric entry','Python result','Paper'])
    df.to_csv(Path(output_folder)/'differences_from_paper.csv',index=False)
    return df
