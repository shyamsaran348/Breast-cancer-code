# %% [markdown]
# # Phase 10: Publication Assets & Architecture Diagram
# This script generates the final Graphviz vector architecture diagram
# and compiles any remaining tables.

# %%
import os
try:
    import graphviz
except ImportError:
    print("Please install graphviz: pip install graphviz")

os.makedirs('paper_assets/figures/fig3_architecture', exist_ok=True)

# %% [markdown]
# ## 1. Generate Architecture Diagram (Publication Quality)

# %%
def create_architecture_diagram():
    try:
        dot = graphviz.Digraph(comment='Dual-Encoder MTL Architecture', format='svg')
        dot.attr(rankdir='TB', size='8,8', fontname='Helvetica')
        
        # Define node styles
        dot.attr('node', shape='box', style='filled,rounded', fontname='Helvetica', fillcolor='#e1f5fe', color='#01579b', penwidth='2')
        
        # Inputs
        dot.node('C_In', 'Clinical Features (n=10)\nAge, Grade, ER, PR, HER2, etc.')
        dot.node('G_In', 'Genomic Features (n=20)\nMKI67, ESR1, ERBB2, TP53, etc.')
        
        # Encoders
        dot.attr('node', fillcolor='#e8f5e9', color='#2e7d32')
        dot.node('C_Enc', 'Clinical Encoder\nDense (64) + ReLU + BN')
        dot.node('G_Enc', 'Genomic Encoder\nDense (64) + ReLU + BN')
        
        # Shared Layers
        dot.attr('node', fillcolor='#fff3e0', color='#e65100')
        dot.node('Concat', 'Concatenation')
        dot.node('S1', 'Shared Dense (256)\nReLU + BN + Dropout(0.3)')
        dot.node('S2', 'Shared Dense (128)\nReLU + Dropout(0.3)')
        
        # Task Heads
        dot.attr('node', fillcolor='#f3e5f5', color='#4a148c')
        dot.node('H_Rec', 'Recurrence Head\nDense (64->32)')
        dot.node('H_Surv', 'Survival Head\nDense (64->32)')
        dot.node('H_Sub', 'Subtype Head\nDense (64->32)')
        
        # Outputs
        dot.attr('node', shape='ellipse', fillcolor='#ffebee', color='#b71c1c')
        dot.node('O_Rec', 'Recurrence Risk\n(Sigmoid)')
        dot.node('O_Surv', 'Survival Log-Risk\n(Cox PH Linear)')
        dot.node('O_Sub', 'IHC Subtype\n(Softmax)')
        
        # Edges
        dot.edge('C_In', 'C_Enc')
        dot.edge('G_In', 'G_Enc')
        
        dot.edge('C_Enc', 'Concat')
        dot.edge('G_Enc', 'Concat')
        
        dot.edge('Concat', 'S1')
        dot.edge('S1', 'S2')
        
        dot.edge('S2', 'H_Rec')
        dot.edge('S2', 'H_Surv')
        dot.edge('S2', 'H_Sub')
        
        dot.edge('H_Rec', 'O_Rec')
        dot.edge('H_Surv', 'O_Surv')
        dot.edge('H_Sub', 'O_Sub')
        
        # Render
        output_path = 'paper_assets/figures/fig3_architecture/architecture'
        dot.render(output_path, view=False) # Renders .svg
        
        # Render PDF and PNG as well
        dot.format = 'pdf'
        dot.render(output_path, view=False)
        dot.format = 'png'
        dot.render(output_path, view=False)
        
        print("✅ High-quality Architecture Diagrams (SVG, PDF, PNG) generated in fig3_architecture/")
    except Exception as e:
        print(f"Graphviz failed (probably not installed on Kaggle system level): {e}")
        print("Install via: !apt-get install graphviz")

create_architecture_diagram()

# %% [markdown]
# ## 2. Generate Hardcoded Clinical Benchmarks (Table 10)

# %%
import pandas as pd
benchmarks = {
    'Tool': ['OncotypeDx (Literature)', 'Mammaprint (Literature)', 'NPI (Literature)', 'Proposed MTL Model'],
    'Recurrence_AUC': ['0.66-0.72', '0.64-0.69', '0.62-0.67', 'Calculated by Model'],
    'Survival_C-index': ['0.63-0.70', '0.62-0.68', '0.61-0.66', 'Calculated by Model'],
    'Explainable': ['No', 'No', 'No', 'Yes (SHAP + MC)']
}
df_bench = pd.DataFrame(benchmarks)
os.makedirs('paper_assets/tables/table10_benchmarks', exist_ok=True)
df_bench.to_csv('paper_assets/tables/table10_benchmarks/table10_benchmarks.csv', index=False)
print("✅ Table 10 Benchmarks generated.")

print("\n🎉 ALL PHASES COMPLETED. Zip the paper_assets/ folder and download it!")
