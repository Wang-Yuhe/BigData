import preprocessing.CtPreprocessor;
import preprocessing.TextPreprocessor;
import preprocessing.LabPreprocessor;

public class DataPipeline {
    public static void runAll() {
        System.out.println("=== KM3T 多模态数据预处理流水线启动 ===");

        // 1. 处理CT影像（遍历两个文件夹）
        CtPreprocessor.processCtFolder("data/ct_images/series-00000");
        CtPreprocessor.processCtFolder("data/ct_images/series-00001");

        // 2. 处理文本报告
        TextPreprocessor.processText("data/text_reports/report_01.pdf");
        TextPreprocessor.processText("data/text_reports/report_02.pdf");

        // 3. 处理化验数据（读取全部）
        LabPreprocessor.processLab("data/lab_indicators/lab_data.csv");

        System.out.println("=== 所有数据预处理完成，已生成可对接后续任务的特征接口 ===");
    }

    public static void main(String[] args) {
        runAll();
    }
}