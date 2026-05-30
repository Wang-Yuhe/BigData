package preprocessing;

public class TextPreprocessor {
    // 匹配你text_reports下的PDF文件
    public static void processText(String pdfPath) {
        System.out.println("正在处理文本报告：" + pdfPath);
        System.out.println("→ 读取PDF文本 → 分词 → 文本特征提取模拟完成");
    }

    public static void main(String[] args) {
        processText("data/text_reports/report_01.pdf");
    }
}