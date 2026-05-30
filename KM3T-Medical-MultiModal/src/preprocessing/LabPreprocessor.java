package preprocessing;

import java.io.File;
import java.io.FileNotFoundException;
import java.util.Scanner;

public class LabPreprocessor {
    public static void processLab(String csvPath) {
        System.out.println("正在读取化验数据：" + csvPath);
        try {
            Scanner sc = new Scanner(new File(csvPath));
            // 跳过表头
            if (sc.hasNextLine()) {
                sc.nextLine();
            }
            int totalCount = 0;
            // 读取CSV文件里的所有行
            while (sc.hasNextLine()) {
                String line = sc.nextLine();
                String[] parts = line.split(",");
                // 打印患者ID和标签
                System.out.println("患者ID：" + parts[0] + " | 标签：" + parts[6]);
                totalCount++;
            }
            sc.close();
            System.out.println("✅ 化验数据读取完成，共读取 " + totalCount + " 条样本");
        } catch (FileNotFoundException e) {
            System.err.println("❌ 错误：找不到文件 " + csvPath);
            e.printStackTrace();
        }
    }

    public static void main(String[] args) {
        processLab("data/lab_indicators/lab_data.csv");
    }
}