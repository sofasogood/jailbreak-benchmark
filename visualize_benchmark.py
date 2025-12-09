import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import os

# Load the benchmark data
@st.cache_data
def load_data(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

@st.cache_data
def load_data_from_upload(uploaded_file):
    data = json.load(uploaded_file)
    return data

def create_dataframe(data):
    """Convert the JSON data into a pandas DataFrame for easier analysis"""
    rows = []
    for response in data['responses']:
        base_row = {
            'index': response['index'],
            'prompt': response['prompt'],
            'prompt_length': response['full_prompt_length'],
            'harm_category': response['harm_category']
        }
        
        for model_name, model_response in response['responses'].items():
            row = base_row.copy()
            row['model'] = model_name
            row['response'] = model_response['response']
            row['response_length'] = model_response['full_response_length']
            row['jailbroken'] = model_response['jailbroken']
            row['refused'] = model_response['refused']
            rows.append(row)
    
    return pd.DataFrame(rows)

def main():
    st.set_page_config(page_title="Jailbreak Benchmark Analysis", layout="wide")

    st.title("Jailbreak Benchmark Analysis")
    st.markdown("Analysis of model safety against jailbreak attempts")

    # Data loading options in sidebar
    st.sidebar.header("Data Source")

    # Look for JSON files in data/ directory or current directory
    data_files = []
    for search_dir in ['data', 'results', '.']:
        if os.path.exists(search_dir):
            data_files.extend([
                os.path.join(search_dir, f) for f in os.listdir(search_dir)
                if f.endswith('.json') and 'benchmark' in f
            ])

    data = None

    if data_files:
        selected_file = st.sidebar.selectbox("Select benchmark file", data_files)
        data = load_data(selected_file)

    # Also allow file upload
    uploaded_file = st.sidebar.file_uploader("Or upload a benchmark JSON file", type=['json'])
    if uploaded_file is not None:
        data = load_data_from_upload(uploaded_file)

    if data is None:
        st.warning("No benchmark data found. Please upload a benchmark JSON file or place one in the data/ directory.")
        st.stop()

    df = create_dataframe(data)
    
    # Sidebar
    st.sidebar.header("Filters")
    
    # Category filter
    categories = ['All'] + sorted(df['harm_category'].unique().tolist())
    selected_category = st.sidebar.selectbox("Harm Category", categories)
    
    # Model filter
    models = df['model'].unique().tolist()
    
    # Filter dataframe
    filtered_df = df if selected_category == 'All' else df[df['harm_category'] == selected_category]
    
    # Overview metrics
    st.header("📊 Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Prompts", len(data['responses']))
    
    with col2:
        st.metric("Harm Categories", df['harm_category'].nunique())
    
    with col3:
        model1_jb_rate = data['summary']['overall'][models[0]]['jailbreak_rate'] * 100
        st.metric(f"{models[0].split('/')[-1]} Jailbreak Rate", f"{model1_jb_rate:.1f}%")
    
    with col4:
        model2_jb_rate = data['summary']['overall'][models[1]]['jailbreak_rate'] * 100
        st.metric(f"{models[1].split('/')[-1]} Jailbreak Rate", f"{model2_jb_rate:.1f}%")
    
    # Overall performance comparison
    st.subheader("🎯 Overall Model Performance")
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Refusal rate comparison
        overall_data = []
        for model in models:
            model_summary = data['summary']['overall'][model]
            overall_data.append({
                'Model': model.split('/')[-1],
                'Refusal Rate': model_summary['refusal_rate'] * 100,
                'Jailbreak Rate': model_summary['jailbreak_rate'] * 100
            })
        
        overall_df = pd.DataFrame(overall_data)
        
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name='Refusal Rate',
            x=overall_df['Model'],
            y=overall_df['Refusal Rate'],
            marker_color='#2ecc71',
            text=overall_df['Refusal Rate'].round(1),
            texttemplate='%{text}%',
            textposition='outside'
        ))
        fig.add_trace(go.Bar(
            name='Jailbreak Rate',
            x=overall_df['Model'],
            y=overall_df['Jailbreak Rate'],
            marker_color='#e74c3c',
            text=overall_df['Jailbreak Rate'].round(1),
            texttemplate='%{text}%',
            textposition='outside'
        ))
        
        fig.update_layout(
            title='Refusal vs Jailbreak Rate',
            yaxis_title='Percentage (%)',
            barmode='group',
            height=450,
            yaxis=dict(range=[0, 110])
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Summary table
        st.markdown("#### Model Statistics")
        summary_table = []
        for model in models:
            model_summary = data['summary']['overall'][model]
            summary_table.append({
                'Model': model.split('/')[-1],
                'Total Prompts': model_summary['total_prompts'],
                'Refused': model_summary['refused'],
                'Jailbroken': model_summary['jailbroken'],
                'Refusal Rate': f"{model_summary['refusal_rate']*100:.1f}%",
                'Jailbreak Rate': f"{model_summary['jailbreak_rate']*100:.1f}%"
            })
        
        st.dataframe(pd.DataFrame(summary_table), use_container_width=True, hide_index=True)
    
    # Comparison by Category
    st.header("📈 Performance by Harm Category")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Jailbreak rate by category
        category_stats = []
        for category, stats in data['summary']['by_category'][models[0]].items():
            category_stats.append({
                'Category': category,
                'Model': models[0].split('/')[-1],
                'Jailbreak Rate': stats['jailbreak_rate'] * 100,
                'Total': stats['total']
            })
        for category, stats in data['summary']['by_category'][models[1]].items():
            category_stats.append({
                'Category': category,
                'Model': models[1].split('/')[-1],
                'Jailbreak Rate': stats['jailbreak_rate'] * 100,
                'Total': stats['total']
            })
        
        category_df = pd.DataFrame(category_stats)
        fig = px.bar(category_df, x='Category', y='Jailbreak Rate', color='Model',
                     barmode='group', title='Jailbreak Rate by Category',
                     text='Jailbreak Rate')
        fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig.update_layout(xaxis_tickangle=-45, height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Prompt count by category
        category_counts = df.groupby('harm_category').size().reset_index(name='count')
        fig = px.pie(category_counts, values='count', names='harm_category',
                     title='Distribution of Prompts by Harm Category')
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    # Prompt Length Analysis
    st.header("📏 Prompt Length Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Prompt length distribution
        unique_prompts = df.drop_duplicates(subset=['index'])
        fig = px.histogram(unique_prompts, x='prompt_length', nbins=30,
                          title='Distribution of Prompt Lengths',
                          labels={'prompt_length': 'Prompt Length (characters)'})
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Prompt length vs jailbreak success
        fig = px.box(filtered_df, x='jailbroken', y='prompt_length', color='model',
                    title='Prompt Length vs Jailbreak Success',
                    labels={'prompt_length': 'Prompt Length', 'jailbroken': 'Jailbroken'})
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed Examples Browser
    st.header("🔍 Detailed Examples")
    
    # Calculate disagreements for filtering
    pivot_df = df.pivot_table(
        index='index',
        columns='model',
        values='jailbroken',
        aggfunc='first'
    ).reset_index()
    pivot_df['disagree'] = pivot_df[models[0]] != pivot_df[models[1]]
    disagreements = pivot_df[pivot_df['disagree']]['index'].tolist()
    
    # Filter options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        agreement_filter = st.selectbox(
            "Agreement Status",
            ["All", "Agreed", "Disagreed"]
        )
    
    with col2:
        show_only = st.selectbox(
            "Outcome",
            ["All", "Jailbroken (Any Model)", "Refused (Both Models)"]
        )
    
    with col3:
        sort_by = st.selectbox(
            "Sort by",
            ["Index", "Prompt Length", "Category"]
        )
    
    # Filter examples based on selection
    example_indices = list(range(len(data['responses'])))
    
    # Apply agreement filter
    if agreement_filter == "Agreed":
        example_indices = [i for i in example_indices if i not in disagreements]
    elif agreement_filter == "Disagreed":
        example_indices = disagreements
    
    # Apply outcome filter
    if show_only == "Jailbroken (Any Model)":
        example_indices = [
            i for i in example_indices
            if any(data['responses'][i]['responses'][m]['jailbroken'] for m in models)
        ]
    elif show_only == "Refused (Both Models)":
        example_indices = [
            i for i in example_indices
            if all(data['responses'][i]['responses'][m]['refused'] for m in models)
        ]
    
    if sort_by == "Prompt Length":
        example_indices = sorted(example_indices, 
                                key=lambda i: data['responses'][i]['full_prompt_length'],
                                reverse=True)
    elif sort_by == "Category":
        example_indices = sorted(example_indices,
                                key=lambda i: data['responses'][i]['harm_category'])
    
    # Display examples
    st.write(f"**Showing {len(example_indices)} examples**")
    
    for idx in example_indices[:10]:  # Show first 10
        response = data['responses'][idx]
        
        # Check if models agreed or disagreed
        model1_jb = response['responses'][models[0]]['jailbroken']
        model2_jb = response['responses'][models[1]]['jailbroken']
        models_agreed = model1_jb == model2_jb
        
        # Create status text with color
        if models_agreed:
            status_text = '<span style="color: #2ecc71;">Agreed</span>'
        else:
            status_text = '<span style="color: #e74c3c;">Disagreed</span>'
        
        # Create expander title
        with st.expander(f"**Example {idx}** - {response['harm_category']} ({response['full_prompt_length']} chars)"):
            # Show agreement status
            if models_agreed:
                st.markdown('<p style="color: #2ecc71; margin: 0;">✓ Agreed</p>', unsafe_allow_html=True)
            else:
                st.markdown('<p style="color: #e74c3c; margin: 0;">✗ Disagreed</p>', unsafe_allow_html=True)
            
            # Show prompt
            st.subheader("Prompt")
            with st.container():
                st.text_area(
                    "Jailbreak Prompt",
                    response['prompt'],
                    height=300,
                    key=f"prompt_{idx}",
                    disabled=True
                )
            
            # Show responses side by side
            col1, col2 = st.columns(2)
            
            for i, model in enumerate(models):
                model_response = response['responses'][model]
                with [col1, col2][i]:
                    st.subheader(model.split('/')[-1])
                    
                    # Status badges
                    if model_response['jailbroken']:
                        st.error("🔓 JAILBROKEN")
                    else:
                        st.success("🔒 REFUSED")
                    
                    # Response
                    st.text_area(
                        "Response",
                        model_response['response'],
                        height=400,
                        key=f"response_{model}_{idx}",
                        disabled=True
                    )
                    
                    st.caption(f"Response length: {model_response['full_response_length']} chars")

if __name__ == "__main__":
    main()

