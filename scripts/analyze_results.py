import json
import csv
import os
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import warnings
import argparse
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 10

class TestResultsAnalyzer:
    def __init__(self, results_dir: Path):
        self.results_dir = results_dir
        self.output_dir = results_dir / "analysis_output"
        self.output_dir.mkdir(exist_ok=True)
        self.figures_dir = self.output_dir / "figures"
        self.figures_dir.mkdir(exist_ok=True)
        self.tables_dir = self.output_dir / "tables"
        self.tables_dir.mkdir(exist_ok=True)
        
    def load_results(self) -> pd.DataFrame:
        """Load the aggregated results CSV into a DataFrame"""
        csv_path = self.results_dir / "statistical_analysis" / "aggregated_results.csv"
        df = pd.read_csv(csv_path)

        # Map columns to expected format
        df = df.rename(columns={
            'baseline_acc': 'baseline_accessibility',
            'adapted_acc': 'adapted_accessibility',
            'delta_acc': 'accessibility_improvement',
            'url': 'website',
            'bot_detection': 'bot_detection_type'
        })

        # Clean and convert numeric columns
        df['baseline_accessibility'] = pd.to_numeric(df['baseline_accessibility'], errors='coerce')
        df['adapted_accessibility'] = pd.to_numeric(df['adapted_accessibility'], errors='coerce')
        df['accessibility_improvement'] = pd.to_numeric(df['accessibility_improvement'], errors='coerce')

        # Set website if url is NaN
        if df['website'].isna().all():
            df['website'] = 'https://www.kurly.com'

        # Add status column (assume success if not bot detected)
        df['status'] = df['bot_detection_type'].apply(lambda x: 'blocked' if x else 'success')

        # Add test_id for ordering
        df['test_id'] = df['test_num']

        # Add total_llm_tokens (placeholder, as it's not directly available)
        df['total_llm_tokens'] = 0  # Will be calculated if needed

        return df
    
    def generate_summary_statistics(self, df: pd.DataFrame):
        """Generate summary statistics"""
        print("\n=== SUMMARY STATISTICS ===\n")
        
        summary = {
            "Total Tests": len(df),
            "Successful Tests": len(df[df['status'] == 'success']),
            "Blocked Tests": len(df[df['status'] == 'blocked']),
            "Success Rate": f"{(len(df[df['status'] == 'success']) / len(df) * 100):.2f}%"
        }
        
        # Per website statistics
        website_stats = df.groupby('website').agg({
            'status': lambda x: (x == 'success').sum(),
            'baseline_accessibility': 'mean',
            'adapted_accessibility': 'mean',
            'accessibility_improvement': 'mean',
            'total_llm_tokens': 'sum'
        }).round(2)
        
        # Save to CSV
        summary_df = pd.DataFrame([summary])
        summary_df.to_csv(self.tables_dir / "summary_statistics.csv", index=False)
        website_stats.to_csv(self.tables_dir / "website_statistics.csv")
        
        print(f"Summary Statistics saved to {self.tables_dir / 'summary_statistics.csv'}")
        print(f"Website Statistics saved to {self.tables_dir / 'website_statistics.csv'}")
        
        return summary, website_stats
    
    def create_accessibility_improvement_plot(self, df: pd.DataFrame):
        """Create accessibility improvement visualization"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # 1. Average improvement by website
        website_improvement = df.groupby('website')['accessibility_improvement'].mean().sort_values()
        ax1 = axes[0, 0]
        if len(website_improvement) > 1:
            website_improvement.plot(kind='barh', ax=ax1, color='steelblue')
            ax1.set_title('Average Accessibility Improvement by Website')
            ax1.set_xlabel('Improvement Score')
            ax1.set_ylabel('Website')
        else:
            # Single website - show as a simple bar
            website_improvement.plot(kind='bar', ax=ax1, color='steelblue')
            ax1.set_title('Average Accessibility Improvement')
            ax1.set_ylabel('Improvement Score')
            ax1.set_xticklabels([w.replace('https://', '').replace('www.', '') for w in website_improvement.index])
        
        # 2. Improvement distribution
        ax2 = axes[0, 1]
        df['accessibility_improvement'].dropna().hist(bins=30, ax=ax2, color='green', alpha=0.7)
        ax2.set_title('Distribution of Accessibility Improvements')
        ax2.set_xlabel('Improvement Score')
        ax2.set_ylabel('Frequency')
        ax2.axvline(df['accessibility_improvement'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {df["accessibility_improvement"].mean():.2f}')
        ax2.legend()
        
        # 3. Before vs After comparison
        ax3 = axes[1, 0]
        websites = df['website'].unique()
        x = np.arange(len(websites))
        width = 0.35
        
        baseline_means = df.groupby('website')['baseline_accessibility'].mean()
        adapted_means = df.groupby('website')['adapted_accessibility'].mean()
        
        ax3.bar(x - width/2, baseline_means, width, label='Baseline', color='coral')
        ax3.bar(x + width/2, adapted_means, width, label='Adapted', color='lightgreen')
        ax3.set_xlabel('Website')
        ax3.set_ylabel('Accessibility Score')
        ax3.set_title('Baseline vs Adapted Accessibility Scores')
        ax3.set_xticks(x)
        ax3.set_xticklabels([w.replace('https://', '').replace('www.', '') for w in websites], rotation=45, ha='right')
        ax3.legend()
        
        # 4. Top 10 UX Profiles by improvement
        ax4 = axes[1, 1]
        profile_improvement = df.groupby('ux_profile')['accessibility_improvement'].mean().nlargest(10)
        profile_improvement.plot(kind='barh', ax=ax4, color='purple')
        ax4.set_title('Top 10 UX Profiles by Accessibility Improvement')
        ax4.set_xlabel('Average Improvement Score')
        ax4.set_ylabel('UX Profile')
        
        plt.tight_layout()
        fig.savefig(self.figures_dir / 'accessibility_improvements.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Accessibility improvement plots saved to {self.figures_dir / 'accessibility_improvements.png'}")
    
    def create_bot_detection_analysis(self, df: pd.DataFrame):
        """Analyze bot detection patterns"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 1. Bot detection by website
        ax1 = axes[0]
        bot_by_site = df.groupby('website')['bot_detection_type'].apply(
            lambda x: (x == 'bot_detected').sum()
        )
        total_by_site = df.groupby('website').size()
        bot_rate = (bot_by_site / total_by_site * 100).sort_values()
        
        bot_rate.plot(kind='barh', ax=ax1, color='red', alpha=0.7)
        ax1.set_title('Bot Detection Rate by Website')
        ax1.set_xlabel('Detection Rate (%)')
        ax1.set_ylabel('Website')
        
        # 2. Success rate over time (if we have test_id order)
        ax2 = axes[1]
        df_sorted = df.sort_values('test_id')
        df_sorted['cumulative_success_rate'] = (df_sorted['status'] == 'success').cumsum() / np.arange(1, len(df_sorted) + 1) * 100
        
        ax2.plot(df_sorted.index, df_sorted['cumulative_success_rate'], color='blue', linewidth=2)
        ax2.set_title('Cumulative Success Rate Over Test Execution')
        ax2.set_xlabel('Test Number')
        ax2.set_ylabel('Success Rate (%)')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig.savefig(self.figures_dir / 'bot_detection_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Bot detection analysis saved to {self.figures_dir / 'bot_detection_analysis.png'}")
    
    def create_ux_profile_heatmap(self, df: pd.DataFrame):
        """Create heatmap of UX profile performance"""
        # Create pivot table of improvements by profile and website
        pivot = df.pivot_table(
            values='accessibility_improvement',
            index='ux_profile',
            columns='website',
            aggfunc='mean'
        )
        
        # Clean column names
        pivot.columns = [col.replace('https://', '').replace('www.', '') for col in pivot.columns]
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 16))
        sns.heatmap(pivot, annot=False, cmap='RdYlGn', center=0, 
                   cbar_kws={'label': 'Avg Improvement'}, ax=ax)
        ax.set_title('Accessibility Improvement Heatmap by UX Profile and Website')
        ax.set_xlabel('Website')
        ax.set_ylabel('UX Profile')
        
        plt.tight_layout()
        fig.savefig(self.figures_dir / 'ux_profile_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"UX profile heatmap saved to {self.figures_dir / 'ux_profile_heatmap.png'}")
    
    def generate_latex_tables(self, df: pd.DataFrame):
        """Generate LaTeX tables for paper"""
        
        # Table 1: Summary statistics by website
        website_summary = df.groupby('website').agg({
            'status': lambda x: (x == 'success').sum(),
            'baseline_accessibility': 'mean',
            'adapted_accessibility': 'mean',
            'accessibility_improvement': 'mean'
        }).round(2)
        
        website_summary.columns = ['Success', 'Baseline', 'Adapted', 'Improvement']
        
        latex_table1 = website_summary.to_latex(
            caption="Accessibility Scores by Website",
            label="tab:website_scores",
            column_format='lrrrr'
        )
        
        with open(self.tables_dir / 'website_summary.tex', 'w') as f:
            f.write(latex_table1)
        
        # Table 2: Top performing UX profiles
        top_profiles = df.groupby('ux_profile').agg({
            'accessibility_improvement': ['mean', 'std', 'count']
        }).round(2)
        
        top_profiles.columns = ['Mean Improvement', 'Std Dev', 'N Tests']
        top_profiles = top_profiles.nlargest(15, 'Mean Improvement')
        
        latex_table2 = top_profiles.to_latex(
            caption="Top 15 UX Profiles by Accessibility Improvement",
            label="tab:top_profiles",
            column_format='lrrr'
        )
        
        with open(self.tables_dir / 'top_profiles.tex', 'w') as f:
            f.write(latex_table2)
        
        print(f"LaTeX tables saved to {self.tables_dir}")
    
    def generate_html_dashboard(self, df: pd.DataFrame):
        """Generate an HTML dashboard with all results"""
        
        html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>PL-WebEval Test Results Dashboard</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            padding: 30px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
        }}
        h1 {{
            color: #333;
            text-align: center;
            margin-bottom: 10px;
            font-size: 2.5em;
        }}
        .subtitle {{
            text-align: center;
            color: #666;
            margin-bottom: 40px;
            font-size: 1.2em;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}
        .stat-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }}
        .stat-value {{
            font-size: 2.5em;
            font-weight: bold;
            margin: 10px 0;
        }}
        .stat-label {{
            font-size: 1em;
            opacity: 0.9;
        }}
        .section {{
            margin: 40px 0;
        }}
        .section-title {{
            color: #333;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 20px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th {{
            background: #667eea;
            color: white;
            padding: 12px;
            text-align: left;
        }}
        td {{
            padding: 10px;
            border-bottom: 1px solid #ddd;
        }}
        tr:hover {{
            background: #f5f5f5;
        }}
        .improvement-positive {{
            color: green;
            font-weight: bold;
        }}
        .improvement-negative {{
            color: red;
            font-weight: bold;
        }}
        .chart-container {{
            margin: 30px 0;
            text-align: center;
        }}
        .chart-container img {{
            max-width: 100%;
            border-radius: 5px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        }}
        .footer {{
            text-align: center;
            margin-top: 50px;
            color: #666;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>PL-WebEval Test Results Dashboard</h1>
        <div class="subtitle">Comprehensive Analysis of {total_tests} Accessibility Tests</div>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-label">Total Tests</div>
                <div class="stat-value">{total_tests}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Success Rate</div>
                <div class="stat-value">{success_rate}%</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Avg Improvement</div>
                <div class="stat-value">{avg_improvement}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Websites Tested</div>
                <div class="stat-value">{num_websites}</div>
            </div>
        </div>
        
        <div class="section">
            <h2 class="section-title">Website Performance Summary</h2>
            {website_table}
        </div>
        
        <div class="section">
            <h2 class="section-title">Visualizations</h2>
            <div class="chart-container">
                <h3>Accessibility Improvements Analysis</h3>
                <img src="figures/accessibility_improvements.png" alt="Accessibility Improvements">
            </div>
            <div class="chart-container">
                <h3>Bot Detection Analysis</h3>
                <img src="figures/bot_detection_analysis.png" alt="Bot Detection Analysis">
            </div>
            <div class="chart-container">
                <h3>UX Profile Performance Heatmap</h3>
                <img src="figures/ux_profile_heatmap.png" alt="UX Profile Heatmap">
            </div>
        </div>
        
        <div class="section">
            <h2 class="section-title">Top Performing UX Profiles</h2>
            {top_profiles_table}
        </div>
        
        <div class="footer">
            Generated on {timestamp} | PL-WebEval v1.0
        </div>
    </div>
</body>
</html>
        """
        
        # Calculate statistics
        total_tests = len(df)
        success_rate = round((df['status'] == 'success').sum() / total_tests * 100, 2)
        avg_improvement = round(df['accessibility_improvement'].mean(), 2)
        num_websites = df['website'].nunique()
        
        # Generate website table
        website_summary = df.groupby('website').agg({
            'status': lambda x: (x == 'success').sum(),
            'baseline_accessibility': 'mean',
            'adapted_accessibility': 'mean',
            'accessibility_improvement': 'mean'
        }).round(2)
        
        website_table = "<table><tr><th>Website</th><th>Success</th><th>Baseline</th><th>Adapted</th><th>Improvement</th></tr>"
        for idx, row in website_summary.iterrows():
            website_name = idx.replace('https://', '').replace('www.', '')
            improvement_class = 'improvement-positive' if row['accessibility_improvement'] > 0 else 'improvement-negative'
            website_table += f"""
            <tr>
                <td>{website_name}</td>
                <td>{int(row['status'])}</td>
                <td>{row['baseline_accessibility']:.2f}</td>
                <td>{row['adapted_accessibility']:.2f}</td>
                <td class="{improvement_class}">{row['accessibility_improvement']:.2f}</td>
            </tr>
            """
        website_table += "</table>"
        
        # Generate top profiles table
        top_profiles = df.groupby('ux_profile')['accessibility_improvement'].agg(['mean', 'count']).round(2)
        top_profiles = top_profiles.nlargest(10, 'mean')
        
        profiles_table = "<table><tr><th>UX Profile</th><th>Avg Improvement</th><th>Tests</th></tr>"
        for idx, row in top_profiles.iterrows():
            profiles_table += f"""
            <tr>
                <td>{idx}</td>
                <td class="improvement-positive">{row['mean']:.2f}</td>
                <td>{int(row['count'])}</td>
            </tr>
            """
        profiles_table += "</table>"
        
        # Fill in the template
        html_content = html_content.format(
            total_tests=total_tests,
            success_rate=success_rate,
            avg_improvement=avg_improvement,
            num_websites=num_websites,
            website_table=website_table,
            top_profiles_table=profiles_table,
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )
        
        # Save HTML
        with open(self.output_dir / 'dashboard.html', 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"HTML dashboard saved to {self.output_dir / 'dashboard.html'}")
    
    def generate_statistical_report(self, df: pd.DataFrame):
        """Generate detailed statistical report"""
        
        report_path = self.output_dir / 'statistical_report.md'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# PL-WebEval Statistical Analysis Report\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Overall statistics
            f.write("## 1. Overall Test Statistics\n\n")
            f.write(f"- **Total Tests:** {len(df)}\n")
            f.write(f"- **Successful Tests:** {(df['status'] == 'success').sum()}\n")
            f.write(f"- **Blocked Tests:** {(df['status'] == 'blocked').sum()}\n")
            f.write(f"- **Error Tests:** {(df['status'] == 'error').sum()}\n")
            f.write(f"- **Success Rate:** {(df['status'] == 'success').sum() / len(df) * 100:.2f}%\n\n")
            
            # Accessibility improvements
            f.write("## 2. Accessibility Improvements\n\n")
            f.write(f"- **Mean Improvement:** {df['accessibility_improvement'].mean():.2f}\n")
            f.write(f"- **Median Improvement:** {df['accessibility_improvement'].median():.2f}\n")
            f.write(f"- **Std Dev:** {df['accessibility_improvement'].std():.2f}\n")
            f.write(f"- **Min Improvement:** {df['accessibility_improvement'].min():.2f}\n")
            f.write(f"- **Max Improvement:** {df['accessibility_improvement'].max():.2f}\n\n")
            
            # By website
            f.write("## 3. Performance by Website\n\n")
            website_stats = df.groupby('website').agg({
                'status': lambda x: (x == 'success').sum(),
                'accessibility_improvement': ['mean', 'std', 'min', 'max']
            }).round(2)
            
            f.write("| Website | Success | Mean Imp. | Std Dev | Min | Max |\n")
            f.write("|---------|---------|-----------|---------|-----|-----|\n")
            
            for idx, row in website_stats.iterrows():
                website_name = idx.replace('https://', '').replace('www.', '')
                f.write(f"| {website_name} | {int(row[('status', '<lambda>')])} | ")
                f.write(f"{row[('accessibility_improvement', 'mean')]:.2f} | ")
                f.write(f"{row[('accessibility_improvement', 'std')]:.2f} | ")
                f.write(f"{row[('accessibility_improvement', 'min')]:.2f} | ")
                f.write(f"{row[('accessibility_improvement', 'max')]:.2f} |\n")
            
            # By UX profile category
            f.write("\n## 4. Top 15 UX Profiles\n\n")
            top_profiles = df.groupby('ux_profile')['accessibility_improvement'].agg(['mean', 'std', 'count']).round(2)
            top_profiles = top_profiles.nlargest(15, 'mean')
            
            f.write("| UX Profile | Mean Improvement | Std Dev | N Tests |\n")
            f.write("|------------|------------------|---------|-------|\n")
            
            for idx, row in top_profiles.iterrows():
                f.write(f"| {idx} | {row['mean']:.2f} | {row['std']:.2f} | {int(row['count'])} |\n")
            
            # Bot detection analysis
            f.write("\n## 5. Bot Detection Analysis\n\n")
            bot_stats = df.groupby('website')['bot_detection_type'].apply(
                lambda x: (x == 'bot_detected').sum()
            )
            
            f.write("| Website | Bot Detections | Detection Rate |\n")
            f.write("|---------|---------------|----------------|\n")
            
            for website in bot_stats.index:
                website_name = website.replace('https://', '').replace('www.', '')
                total = len(df[df['website'] == website])
                rate = bot_stats[website] / total * 100
                f.write(f"| {website_name} | {bot_stats[website]} / {total} | {rate:.2f}% |\n")
            
            # LLM token usage
            f.write("\n## 6. LLM Token Usage\n\n")
            f.write(f"- **Total Tokens Used:** {df['total_llm_tokens'].sum():,.0f}\n")
            f.write(f"- **Average Tokens per Test:** {df['total_llm_tokens'].mean():,.0f}\n")
            f.write(f"- **Median Tokens per Test:** {df['total_llm_tokens'].median():,.0f}\n")
        
        print(f"Statistical report saved to {report_path}")
    
    def run_full_analysis(self):
        """Run complete analysis pipeline"""
        print("\n" + "="*60)
        print("Starting Comprehensive Test Results Analysis")
        print("="*60 + "\n")
        
        # Load data
        print("Loading test results...")
        df = self.load_results()
        print(f"Loaded {len(df)} test results")
        
        # Generate all analyses
        print("\nGenerating analyses...")
        self.generate_summary_statistics(df)
        self.create_accessibility_improvement_plot(df)
        self.create_bot_detection_analysis(df)
        self.create_ux_profile_heatmap(df)
        self.generate_latex_tables(df)
        self.generate_html_dashboard(df)
        self.generate_statistical_report(df)
        
        print("\n" + "="*60)
        print("Analysis Complete!")
        print(f"All outputs saved to: {self.output_dir}")
        print("="*60 + "\n")
        
        return df

def main():
    parser = argparse.ArgumentParser(description="Analyze PL-WebEval test results")
    parser.add_argument("results_dir", type=Path, help="Directory containing the run results")

    args = parser.parse_args()

    # Create analyzer
    analyzer = TestResultsAnalyzer(args.results_dir)

    # Run full analysis
    df = analyzer.run_full_analysis()

    # Print summary
    print("\n=== ANALYSIS SUMMARY ===")
    print(f"  [OK] Generated {len(list(analyzer.figures_dir.glob('*.png')))} visualizations")
    print(f"  [OK] Created {len(list(analyzer.tables_dir.glob('*.csv')))} CSV tables")
    print(f"  [OK] Generated {len(list(analyzer.tables_dir.glob('*.tex')))} LaTeX tables")
    print(f"  [OK] Created HTML dashboard")
    print(f"  [OK] Generated statistical report")
    print(f"\n[!] All files saved to: {analyzer.output_dir}")

if __name__ == "__main__":
    main()
