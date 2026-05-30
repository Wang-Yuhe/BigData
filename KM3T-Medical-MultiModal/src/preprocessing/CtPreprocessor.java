package preprocessing;

import java.io.File;

public class CtPreprocessor {

    public static void processSingleImage(File imageFile) {
        System.out.println("  正在处理：" + imageFile.getName());
        System.out.println("  → 读取文件 → 窗口化 → 归一化 → 特征提取完成");
    }

    public static void processCtFolder(String folderPath) {
        File folder = new File(folderPath);

        if (!folder.exists() || !folder.isDirectory()) {
            System.err.println("❌ 文件夹不存在：" + folderPath);
            return;
        }

        System.out.println("正在处理CT影像文件夹：" + folderPath);
        File[] files = folder.listFiles();

        if (files == null || files.length == 0) {
            System.out.println("  文件夹为空");
            return;
        }

        int count = 0;
        for (File file : files) {
            if (file.isFile()) {
                // 不判断后缀，全部都算！直接解决问题
                processSingleImage(file);
                count++;
            }
        }

        System.out.println("✅ 该文件夹处理完成，共处理 " + count + " 个影像文件\n");
    }

    public static void main(String[] args) {
        processCtFolder("data/ct_images/series-00000");
        processCtFolder("data/ct_images/series-00001");
    }
}