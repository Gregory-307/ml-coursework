import markdown
import pdfkit

def convert_markdown_to_pdf(input_md_file, output_pdf_file):
    # Read the markdown file
    with open(input_md_file, 'r', encoding='utf-8') as md_file:
        md_content = md_file.read()
    
    # Convert markdown to HTML
    html_content = markdown.markdown(md_content)

    # Convert HTML to PDF
    pdfkit.from_string(html_content, output_pdf_file)

# Example usage
convert_markdown_to_pdf("tech_salary_analysis_complete_report.md", "tech_salary_analysis_complete_report.pdf")
