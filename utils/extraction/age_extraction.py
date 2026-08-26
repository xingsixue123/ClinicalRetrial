"""
年龄信息提取模块（改进版 - 修复句子分割和识别问题）

主要改进：
1. 修复列表项分割问题 - 每个 '-' 开头的条目应该是独立句子
2. 增强年龄模式识别，支持更多变体（如 "> or =", "< or ="）
3. 优化句子完整性判断逻辑
4. 改进年龄相关性判断，避免误判
"""
import re
import pandas as pd
from typing import Tuple, List, Optional


def clean_protocol(protocol):
    """
    清理 protocol 文本（改进版 - 修复列表项分割）
    
    关键改进：
    1. 将每个 '-' 开头的列表项视为独立句子（不再合并）
    2. 保持段落内句子的完整性
    3. 支持多种列表标记（-, •, *, 数字编号等）
    
    Args:
        protocol: 原始 protocol 文本
    
    Returns:
        list: 清理后的句子列表
    """
    if pd.isnull(protocol) or not isinstance(protocol, str):
        return []
    
    protocol = protocol.lower()
    
    # Step 1: 按行分割（保留所有换行）
    lines = protocol.replace('\r\n', '\n').split('\n')
    
    # Step 2: 处理每一行
    cleaned_sentences = []
    current_sentence = ""
    
    for line in lines:
        line = line.strip()
        
        if not line:
            # 空行 - 保存当前句子
            if current_sentence:
                cleaned_sentences.append(current_sentence)
                current_sentence = ""
            continue
        
        # 检查是否是列表项标记
        is_list_item = re.match(r'^[-•*]\s+', line) or re.match(r'^\d+[\.)]\s+', line)
        
        if is_list_item:
            # 列表项 - 保存之前的句子，开始新句子
            if current_sentence:
                cleaned_sentences.append(current_sentence)
            # 移除列表标记
            current_sentence = re.sub(r'^[-•*]\s+', '', line)
            current_sentence = re.sub(r'^\d+[\.)]\s+', '', current_sentence)
        else:
            # 检查是否是标题行（如 "inclusion criteria:", "exclusion criteria:"）
            is_header = re.match(r'^(inclusion|exclusion)\s+(criteria|requirements?)[:：]?\s*$', line)
            
            if is_header:
                # 标题行 - 保存之前的句子
                if current_sentence:
                    cleaned_sentences.append(current_sentence)
                    current_sentence = ""
                cleaned_sentences.append(line)
            else:
                # 普通行 - 判断是否应该合并到当前句子
                if current_sentence:
                    # 如果当前句子不完整（不以标点结尾），则合并
                    if not current_sentence.rstrip().endswith(('.', ';', ':', '!', '?', ')')):
                        current_sentence += ' ' + line
                    else:
                        # 当前句子完整，保存并开始新句子
                        cleaned_sentences.append(current_sentence)
                        current_sentence = line
                else:
                    # 开始新句子
                    current_sentence = line
    
    # 添加最后一个句子
    if current_sentence:
        cleaned_sentences.append(current_sentence)
    
    # Step 3: 清理多余空格
    cleaned_sentences = [' '.join(s.split()) for s in cleaned_sentences if s.strip()]
    
    return cleaned_sentences


def split_inclusion_exclusion(protocol):
    """
    将 protocol 分为 inclusion 和 exclusion 两部分
    
    Args:
        protocol: 原始 protocol 文本
    
    Returns:
        (inclusion_criteria, exclusion_criteria): 两个句子列表
    """
    protocol_split = clean_protocol(protocol)
    
    if not protocol_split:
        return [], []
    
    inclusion_idx = len(protocol_split)
    exclusion_idx = len(protocol_split)
    
    # 查找 inclusion 标记
    for idx, sentence in enumerate(protocol_split):
        if re.search(r'\binclusion\b', sentence):
            inclusion_idx = idx
            break
    
    # 查找 exclusion 标记
    for idx, sentence in enumerate(protocol_split):
        if re.search(r'\bexclusion\b', sentence):
            exclusion_idx = idx
            break
    
    # 根据找到的索引分割
    if inclusion_idx < exclusion_idx < len(protocol_split):
        # 跳过 inclusion 标题行本身
        inclusion_criteria = protocol_split[inclusion_idx + 1:exclusion_idx]
        # 跳过 exclusion 标题行本身
        exclusion_criteria = protocol_split[exclusion_idx + 1:]
    elif inclusion_idx < len(protocol_split):
        inclusion_criteria = protocol_split[inclusion_idx + 1:]
        exclusion_criteria = []
    elif exclusion_idx < len(protocol_split):
        inclusion_criteria = []
        exclusion_criteria = protocol_split[exclusion_idx + 1:]
    else:
        inclusion_criteria = protocol_split
        exclusion_criteria = []
    
    return inclusion_criteria, exclusion_criteria


def parse_age_value(age_str):
    """
    从 minimum_age/maximum_age 列中提取年龄数字
    
    Args:
        age_str: 例如 "18 Years", "65 Years"
    
    Returns:
        int or None: 提取的年龄数字
    """
    if pd.isnull(age_str) or not isinstance(age_str, str):
        return None
    
    # 匹配 "数字 + 空格 + Years" 格式
    match = re.search(r'(\d+)\s+[Yy]ears?', age_str)
    if match:
        return int(match.group(1))
    
    return None


def extract_age_from_text(text):
    """
    从文本中提取年龄数字（增强版 - 支持更多变体）
    
    主要改进：
    1. 支持 "> or =", "< or =" 等变体
    2. 支持 "≥", "≤" 等 Unicode 符号
    3. 支持复合表达式（如 "<18 or >35 years"）
    4. 更准确地排除时间期限
    
    Args:
        text: 输入文本
    
    Returns:
        list of int: 找到的年龄数字
    """
    # 排除时间期限和医学评分的模式（这些不是年龄）
    exclusion_patterns = [
        # 时间期限（修复：避免匹配 "years of age"）
        r'within\s+\d+\s+(?:years?|months?|weeks?|days?)',
        r'for\s+\d+\s+(?:years?|months?|weeks?|days?)',
        r'in\s+(?:the\s+)?(?:last|past)\s+\d+\s+(?:years?|months?|weeks?|days?)',
        r'during\s+(?:the\s+)?(?:last|past)?\s*\d+\s+(?:years?|months?|weeks?|days?)',
        r'over\s+(?:the\s+)?(?:last|past)?\s*\d+\s+(?:years?|months?|weeks?|days?)',
        r'\d+\s+(?:years?|months?|weeks?|days?)\s+(?:prior|following|before|after)',  # 移除 "of"
        r'(?:previous|current)\s+.*?\d+\s+(?:months?|weeks?)',
        
        # 医学评分系统（重要！）
        r'\bchild[-\s]?pugh[-\s]?(?:turcotte)?\s+(?:score|class|grade)\s+[<>=≤≥]?\s*\d+',
        r'\bchild[-\s]?pugh\s+[abc]\b',
        r'\bmeld\s+(?:score|grade)\s+[<>=≤≥]?\s*\d+',
        r'\becog\s+(?:performance\s+)?(?:status|score)\s+[<>=≤≥]?\s*\d+',
        r'\bkarnofsky\s+(?:performance\s+)?(?:status|score)\s+[<>=≤≥]?\s*\d+',
        r'\bapache\s+(?:ii|iii|iv)?\s+(?:score|grade)\s+[<>=≤≥]?\s*\d+',
        r'\bsofa\s+score\s+[<>=≤≥]?\s*\d+',
        r'\bglasgow\s+coma\s+(?:scale|score)\s+[<>=≤≥]?\s*\d+',
        r'\bmetavir\s+(?:stage|score|grade)\s+[<>=≤≥]?\s*\d+',
        r'\bfibro[-\s]?(?:scan|sure|test)\s*[®]?\s+(?:result\s+)?[<>=≤≥]\s*\d+',  # 更精确
        r'\bapri\s+[<>=≤≥]\s*\d+',  # 移除可选符号
        r'\bbmi\s+[<>=≤≥]\s*\d+',  # 移除可选符号
        r'\bcreatinine\s+clearance\s+[<>=≤≥]\s*\d+',
        r'\begfr\s+[<>=≤≥]\s*\d+',
        r'\bplatelet\s+count\s+[<>=≤≥]\s*\d+',
        r'\bhcv\s+rna\s+\([<>=≤≥]',  # HCV RNA 检测值
        
        # 实验室检测单位（新增！重要）
        r'[<>=≤≥]\s*\d+\.?\d*\s*(?:µu|mu|uu)/ml\b',  # 胰岛素单位
        r'[<>=≤≥]\s*\d+\.?\d*\s*mg/dl\b',  # 血糖、胆固醇等
        r'[<>=≤≥]\s*\d+\.?\d*\s*mmol/l\b',  # 血糖等
        r'[<>=≤≥]\s*\d+\.?\d*\s*g/dl\b',  # 血红蛋白等
        r'[<>=≤≥]\s*\d+\.?\d*\s*mmhg\b',  # 血压
        r'[<>=≤≥]\s*\d+\.?\d*\s*kpa\b',  # 肝脏硬度等
        r'[<>=≤≥]\s*\d+\.?\d*\s*iu/ml\b',  # 病毒载量等
        r'[<>=≤≥]\s*\d+\.?\d*\s*ng/ml\b',  # 肿瘤标志物等
        r'[<>=≤≥]\s*\d+\.?\d*\s*pg/ml\b',  # 激素水平等
        r'[<>=≤≥]\s*\d+\.?\d*\s*u/l\b',  # 酶活性等
        r'[<>=≤≥]\s*\d+\.?\d*\s*cells?/(?:mm³|μl)\b',  # 细胞计数
        r'\bpercentile\b',  # 百分位数（如 BMI percentile）
    ]
    
    # 检查是否匹配排除模式
    for pattern in exclusion_patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return []
    
    # 特殊处理：复合比较表达式（如 "age <18 or >35 years"）
    # 这种模式中，years 只出现在最后，但前面有多个比较符号+数字
    compound_pattern = r'\bage\s+([<>≤≥]=?\s*\d+(?:\s+or\s+[<>≤≥]=?\s*\d+)+)\s*years?'
    compound_match = re.search(compound_pattern, text, re.IGNORECASE)
    if compound_match:
        # 提取所有数字
        numbers = re.findall(r'\d+', compound_match.group(1))
        ages = [int(n) for n in numbers if 0 <= int(n) <= 120]
        if ages:
            return ages
    
    # 匹配年龄模式（增强版）
    age_patterns = [
        # 明确的年龄表达
        r'(\d+)\s*years?\s+of\s+age',
        r'(\d+)\s*years?\s+old',
        
        # 比较运算符 - Unicode 符号（允许后面没有紧跟 years）
        r'[≥]\s*(\d+)(?:\s*years?)?',
        r'[≤]\s*(\d+)(?:\s*years?)?',
        r'[>]\s*(\d+)(?:\s*years?)?',
        r'[<]\s*(\d+)(?:\s*years?)?',
        
        # 比较运算符 - 带 "or" 的变体（重要！）
        r'[>]\s*or\s*[=]\s*(\d+)(?:\s*years?)?',
        r'[<]\s*or\s*[=]\s*(\d+)(?:\s*years?)?',
        r'[>]=?\s*(\d+)(?:\s*years?)?',
        r'[<]=?\s*(\d+)(?:\s*years?)?',
        
        # age: 格式
        r'\bage[:\s]+(\d+)',
        r'\bage[:\s]+(\d+)\s*(?:-|to)\s*(\d+)',
        
        # aged 相关
        r'\baged?\s+(\d+)',
        r'\baged?\s+(\d+)\s*(?:-|to|and)\s*(\d+)',
        
        # 比较运算符（文字）
        r'(?:less|fewer)\s+than\s+(\d+)\s*years?',
        r'(?:more|greater)\s+than\s+(\d+)\s*years?',
        r'(?:under|below)\s+(\d+)\s*years?',
        r'(?:over|above)\s+(\d+)\s*years?',
        r'(?:at\s+least|minimum\s+of?)\s+(\d+)\s*years?',
        r'(?:no\s+more\s+than|maximum\s+of?)\s+(\d+)\s*years?',
        
        # 范围表达
        r'\b(\d+)\s*(?:-|to|and)\s*(\d+)\s*years?\s+(?:of\s+age|old)',
        r'between\s+(\d+)\s+(?:and|to)\s+(\d+)\s*years?',
        r'from\s+(\d+)\s+(?:and|to)\s+(\d+)\s*years?',
        
        # 其他
        r'\b(\d+)\s*years?\s+(?:or\s+)?(?:older|younger)',
        r'(?:minimum|maximum)\s+age[:\s]+(\d+)',
        r'\bage\s+(?:range|limit)[:\s]+(\d+)',
    ]
    
    ages = []
    for pattern in age_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        for match in matches:
            if isinstance(match, tuple):
                ages.extend([int(m) for m in match if m and m.isdigit()])
            elif match:
                ages.append(int(match))
    
    # 过滤合理年龄范围并去重
    ages = list(set([age for age in ages if 0 <= age <= 120]))
    
    return ages


def is_age_related_sentence(sentence, min_age=None, max_age=None):
    """
    判断句子是否与年龄相关（改进版 - 更严格的判断）
    
    重要改进：
    1. 必须同时满足"有年龄数字"和"有年龄上下文"才算年龄相关
    2. 避免将包含数字但无年龄意义的句子误判
    3. 特殊处理以 "age" 开头的句子
    
    Args:
        sentence: 句子文本
        min_age: 最小年龄（可选）
        max_age: 最大年龄（可选）
    
    Returns:
        bool: 是否为年龄相关句子
    """
    sentence_lower = sentence.lower().strip()
    
    # 步骤1: 排除明显的非年龄相关上下文
    exclusion_patterns = [
        r'\bstage\s+\d+',
        r'\bgrade\s+\d+',
        r'\blevel\s+\d+',
        r'within\s+\d+\s+(?:year|month|week|day)',
        r'for\s+\d+\s+(?:year|month|week|day)',
        r'in\s+(?:the\s+)?(?:last|past)\s+\d+',
        r'during\s+(?:the\s+)?(?:last|past)',
        r'over\s+(?:the\s+)?(?:last|past)',
        r'previous\s+.*?use',
        r'current\s+.*?use',
        r'\bpackage\b',
        r'\bdosage\b',
        r'\bpercentage\b',
        r'\bstorage\b',
        r'\bmanage\b',
        r'\bdamage\b',
        r'\busage\b',
        r'\bbmi\s+[<>]',  # BMI 指标不是年龄
    ]
    
    for pattern in exclusion_patterns:
        if re.search(pattern, sentence_lower):
            return False
    
    # 步骤2: 检查强年龄指示模式（这些模式单独出现就足够）
    strong_age_patterns = [
        r'\byears?\s+of\s+age\b',
        r'\byears?\s+old\b',
        r'\bminimum\s+age\b',
        r'\bmaximum\s+age\b',
        r'\bage\s+(?:range|limit|criteria|requirement|restriction)\b',
    ]
    
    has_strong_pattern = False
    for pattern in strong_age_patterns:
        if re.search(pattern, sentence_lower):
            has_strong_pattern = True
            break
    
    # 步骤3: 检查是否有年龄数字
    ages = extract_age_from_text(sentence)
    has_age_number = len(ages) > 0
    
    # 步骤4: 特殊处理 - 如果句子以 "age" 开头且有年龄数字，则必定是年龄相关
    if re.match(r'^age\s+[<>≤≥]', sentence_lower) and has_age_number:
        return True
    
    # 步骤5: 特殊处理 - "aged" 开头
    if re.match(r'^aged?\s+\d+', sentence_lower):
        return True
    
    # 步骤6: 检查年龄上下文关键词
    age_context_patterns = [
        r'\badult\b',
        r'\bpediatric\b',
        r'\belderly\b',
        r'\bchildren\b',
        r'\bchild\b',
        r'\binfant\b',
        r'\badolescent\b',
        r'\bminor\b',
        r'\bneonatal\b',
        r'\bgeriatric\b',
        r'\bwoman\b',
        r'\bman\b',
        r'\bmale\b',
        r'\bfemale\b',
        r'\bpatient\b',
        r'\bparticipant\b',
        r'\bsubject\b',
    ]
    
    has_age_context = any(re.search(pattern, sentence_lower) for pattern in age_context_patterns)
    
    # 步骤7: 综合判断
    # 情况1: 有强年龄模式 → 必定是年龄相关
    if has_strong_pattern:
        return True
    
    # 情况2: 有年龄数字 + 有年龄上下文 → 是年龄相关
    if has_age_number and has_age_context:
        return True
    
    # 情况3: 有年龄数字但无上下文 → 检查是否匹配 min/max_age
    if has_age_number and (min_age is not None or max_age is not None):
        for age in ages:
            if min_age and abs(age - min_age) <= 5:
                return True
            if max_age and abs(age - max_age) <= 5:
                return True
    
    # 其他情况 → 不是年龄相关
    return False


def extract_age_sentences(sentences, min_age=None, max_age=None):
    """
    从句子列表中提取年龄相关的句子
    
    Args:
        sentences: 句子列表
        min_age: 最小年龄（可选）
        max_age: 最大年龄（可选）
    
    Returns:
        (age_sentences, non_age_sentences): 年龄相关句子和非年龄相关句子
    """
    age_sentences = []
    non_age_sentences = []
    
    for sentence in sentences:
        if is_age_related_sentence(sentence, min_age, max_age):
            age_sentences.append(sentence)
        else:
            non_age_sentences.append(sentence)
    
    return age_sentences, non_age_sentences


def process_eligibility_criteria(row):
    """
    处理单行数据的 eligibility criteria
    
    Args:
        row: DataFrame 的一行
    
    Returns:
        dict: 包含 4 个新列的字典
    """
    # 读取原始数据
    criteria_text = row.get('eligibility/criteria/textblock', '')
    min_age_str = row.get('eligibility/minimum_age', None)
    max_age_str = row.get('eligibility/maximum_age', None)
    
    # 解析年龄
    min_age_num = parse_age_value(min_age_str)
    max_age_num = parse_age_value(max_age_str)
    
    # 分割 inclusion 和 exclusion
    inclusion_criteria, exclusion_criteria = split_inclusion_exclusion(criteria_text)
    
    # 提取年龄相关句子
    incl_age, incl_no_age = extract_age_sentences(inclusion_criteria, min_age_num, max_age_num)
    excl_age, excl_no_age = extract_age_sentences(exclusion_criteria, min_age_num, max_age_num)
    
    return {
        'eligibility/incl_text/age_only': incl_age,
        'eligibility/incl_text/without_age': incl_no_age,
        'eligibility/excl_text/age_only': excl_age,
        'eligibility/excl_text/without_age': excl_no_age
    }


def add_age_columns(df):
    """
    为 DataFrame 添加 4 个年龄相关的列
    
    Args:
        df: 输入 DataFrame
    
    Returns:
        DataFrame: 添加了新列的 DataFrame
    """
    print(f"[INFO] Processing age-related sentences for {len(df)} rows...")
    
    # 检查必要的列是否存在
    required_cols = ['eligibility/criteria/textblock']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"[WARN] Missing required columns: {missing_cols}")
        print(f"[WARN] Will use empty values for missing columns")
    
    # 检查可选列
    optional_cols = ['eligibility/minimum_age', 'eligibility/maximum_age']
    available_optional = [col for col in optional_cols if col in df.columns]
    if available_optional:
        print(f"[INFO] Found optional age columns: {available_optional}")
    
    # 初始化新列
    df['eligibility/incl_text/age_only'] = None
    df['eligibility/incl_text/without_age'] = None
    df['eligibility/excl_text/age_only'] = None
    df['eligibility/excl_text/without_age'] = None
    
    # 处理每一行
    try:
        from tqdm import tqdm
        iterator = tqdm(df.iterrows(), total=len(df), desc="Extracting age info")
    except ImportError:
        iterator = df.iterrows()
        print("[INFO] tqdm not available, showing plain progress")
    
    for idx, row in iterator:
        result = process_eligibility_criteria(row)
        df.at[idx, 'eligibility/incl_text/age_only'] = result['eligibility/incl_text/age_only']
        df.at[idx, 'eligibility/incl_text/without_age'] = result['eligibility/incl_text/without_age']
        df.at[idx, 'eligibility/excl_text/age_only'] = result['eligibility/excl_text/age_only']
        df.at[idx, 'eligibility/excl_text/without_age'] = result['eligibility/excl_text/without_age']
    
    # 统计
    print(f"\n[INFO] Age extraction statistics:")
    for col in ['eligibility/incl_text/age_only', 'eligibility/incl_text/without_age', 
                'eligibility/excl_text/age_only', 'eligibility/excl_text/without_age']:
        non_empty = df[col].apply(lambda x: len(x) > 0 if isinstance(x, list) else False).sum()
        print(f"  {col:45s}: {non_empty}/{len(df)} rows have content")
    
    return df


# ==================== 测试函数 ====================
def test_specific_cases():
    """测试三个具体的问题案例"""
    
    print("=" * 100)
    print("测试案例 1: NCT02238496")
    print("=" * 100)
    
    test_case_1 = """Inclusion Criteria:
          -  Histologically confirmed intracranial glioblastoma (GBM), including sub variants
          -  At least 15 unstained slides or at least 1 tissue blocks must be collected from at
             least one prior surgery.
          -  Age > or = 18 years"""
    
    sentences_1 = clean_protocol(test_case_1)
    print(f"\n分割后的句子数: {len(sentences_1)}")
    for i, sent in enumerate(sentences_1, 1):
        is_age = is_age_related_sentence(sent)
        ages = extract_age_from_text(sent)
        print(f"{i}. {'[AGE]' if is_age else '[   ]'} Ages: {ages}")
        print(f"   {sent[:100]}")
    
    print("\n" + "=" * 100)
    print("测试案例 2: NCT02570789")
    print("=" * 100)
    
    test_case_2 = """Inclusion Criteria:
          -  Woman or man ≥ 18 Years old, histologically proven metastatic clear cell (or al least clear cell predominant) RCC"""
    
    sentences_2 = clean_protocol(test_case_2)
    print(f"\n分割后的句子数: {len(sentences_2)}")
    for i, sent in enumerate(sentences_2, 1):
        is_age = is_age_related_sentence(sent)
        ages = extract_age_from_text(sent)
        print(f"{i}. {'[AGE]' if is_age else '[   ]'} Ages: {ages}")
        print(f"   {sent[:100]}")
    
    print("\n" + "=" * 100)
    print("测试案例 3: NCT00501787")
    print("=" * 100)
    
    test_case_3 = """Inclusion Criteria:
          -  Polycystic ovary syndrome (using NIH criteria)
          -  Anovulatory infertility (using WHO criteria)
        Exclusion Criteria:
          -  Age <18 or >35 years
          -  Severe obesity (BMI >35)
          -  Neoplastic, metabolic, hepatic, and cardiovascular disorders or other concurrent
             medical illnesses
          -  Hypothyroidism, hyperprolactinemia, Cushing's syndrome, and non-classical congenital
             adrenal hyperplasia Current or previous (within the last six months) use of oral
             contraceptives, glucocorticoids, antiandrogens, antidiabetic and anti-obesity drugs or
             other hormonal drugs
          -  Previous use of ovulation induction agents
          -  Intention to start a diet or a specific program of physical activity
          -  Organic pelvic diseases
          -  Previous pelvic surgery
          -  Suspected peritoneal factor infertility
          -  Tubal or male factor infertility or sub-fertility"""
    
    inclusion_3, exclusion_3 = split_inclusion_exclusion(test_case_3)
    
    print(f"\n纳入标准句子数: {len(inclusion_3)}")
    for i, sent in enumerate(inclusion_3, 1):
        is_age = is_age_related_sentence(sent)
        ages = extract_age_from_text(sent)
        print(f"{i}. {'[AGE]' if is_age else '[   ]'} Ages: {ages}")
        print(f"   {sent[:100]}")
    
    print(f"\n排除标准句子数: {len(exclusion_3)}")
    excl_age, excl_no_age = extract_age_sentences(exclusion_3)
    
    print(f"\n年龄相关句子 ({len(excl_age)}):")
    for i, sent in enumerate(excl_age, 1):
        ages = extract_age_from_text(sent)
        print(f"{i}. Ages: {ages}")
        print(f"   {sent}")
    
    print(f"\n非年龄相关句子 ({len(excl_no_age)}):")
    for i, sent in enumerate(excl_no_age, 1):
        print(f"{i}. {sent[:100]}{'...' if len(sent) > 100 else ''}")


def test_sentence_splitting():
    """测试句子分割功能"""
    test_text = """exclusion criteria:
-  refused to participate;
-  pregnant;
-  preoperative history of schizophrenia, epilepsy, parkinsonism, or myasthenia gravis;
-  inability to communicate in the preoperative period (coma, profound dementia, or
language barrier);
-  brain injury or neurosurgery;
-  known preoperative left ventricular ejection fraction less than 30%, sick sinus
syndrome, severe sinus bradycardia (<50 beats per min [bpm]), or second degree or
greater atrioventricular block without pacemaker;
-  severe hepatic dysfunction (child-pugh class c);
-  severe renal dysfunction (undergoing dialysis before surgery);
-  less likely to survive for more than 24 hours."""
    
    print("Testing sentence splitting:")
    print("=" * 100)
    
    sentences = clean_protocol(test_text)
    
    print(f"Found {len(sentences)} sentences:\n")
    for i, sent in enumerate(sentences, 1):
        is_age = is_age_related_sentence(sent)
        ages = extract_age_from_text(sent)
        print(f"{i}. {'[AGE]' if is_age else '[   ]'} Ages: {ages}")
        print(f"   {sent[:100]}{'...' if len(sent) > 100 else ''}")
        print()


# if __name__ == "__main__":
#     print("\n" + "=" * 100)
#     print("运行具体案例测试")
#     print("=" * 100 + "\n")
#     test_specific_cases()
    
#     print("\n\n" + "=" * 100)
#     print("运行通用句子分割测试")
#     print("=" * 100 + "\n")
#     test_sentence_splitting()