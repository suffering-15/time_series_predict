import pandas as pd
import os
import glob

def merge_excel_files():
    """
    查找 'dataset' 文件夹下所有 .xlsx 文件，将它们合并，并保存为 'com_finish.xlsx'。
    跳过名字为 'com.xlsx' 和 'com_finish.xlsx' 的文件。
    如果没有 'finish' 列则新增并赋值为 245。
    """
    source_dir = './dataset'
    output_file = os.path.join(source_dir, 'com_finish.xlsx')
    
    excel_files = glob.glob(os.path.join(source_dir, '*.xlsx'))
    
    # 跳过目标文件和 com.xlsx
    excel_files = [f for f in excel_files if os.path.basename(f) not in ('com.xlsx', 'com_finish.xlsx')]

    if not excel_files:
        print(f"在 '{source_dir}' 文件夹中没有找到需要合并的 .xlsx 文件。")
        return

    print("找到以下文件进行合并:")
    for f in excel_files:
        print(f"- {os.path.basename(f)}")

    all_data_frames = []
    for file in excel_files:
        try:
            df = pd.read_excel(file)
            if 'finish' not in df.columns:
                df['finish'] = 245
            all_data_frames.append(df)
            print(f"已成功读取: {os.path.basename(file)}")
        except Exception as e:
            print(f"读取文件 {os.path.basename(file)} 时出错: {e}")

    if not all_data_frames:
        print("没有成功读取任何数据，无法创建合并文件。")
        return

    combined_df = pd.concat(all_data_frames, ignore_index=True, sort=False)
    try:
        combined_df.to_excel(output_file, index=False)
        print(f"\n合并成功！所有数据已保存至: {output_file}")
        print(f"总计合并了 {len(all_data_frames)} 个文件，生成了 {len(combined_df)} 行数据。")
    except Exception as e:
        print(f"\n保存合并文件时出错: {e}")

if __name__ == '__main__':
    merge_excel_files()