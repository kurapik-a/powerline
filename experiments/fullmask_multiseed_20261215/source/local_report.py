"""Summarize saved actual results without changing selection or decoding."""
import json
from pathlib import Path
from local_run import OUT, dump
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    selection=read(OUT/'selection.json');epoch=selection['best_epoch'];folder=OUT/f'epoch_{epoch:03d}'
    val=read(folder/'val/summary.json');train=read(folder/'train/summary.json');audit=read(OUT/'audit.json');check=read(OUT/'checks.json')
    conditional=read(folder/'val/conditional_manual_chunks.json')
    keys=['candidate_pairs','positive_pairs','consecutive_cut_pairs','consecutive_cut_pairs_in_candidates','pair_tp','pair_fp','pair_fn','rejected_pairs','selected_links','correct_identity_links']
    totals={k:sum(x[k] for x in conditional) for k in keys};dump(OUT/'conditional_summary.json',totals)
    lines=['# 局部线迹＋关系预测首轮实验报告','',
        '实际完成64图训练、22图开发验证，原64/22/14划分保留；测试几何未读取。本报告仅描述这一版原型，不能推广为所有局部方法的结论。','',
        '## 训练与选择','',
        f'前端从ImageNet ResNet18重新初始化，100轮，每张图每轮一次256px裁剪，batch8，共800次优化尝试、{audit["skipped"]}次AMP跳步。四图检查另外300步，未继承其权重。正式训练及评估耗时{audit["seconds"]:.1f}秒。',
        f'四图固定patch检查：损失{check["history"][0]["loss"]:.4f}→{check["history"][-1]["loss"]:.4f}，中心线正样本响应{check["positive_response"]:.4f}、远背景{check["background_response"]:.4f}。这不是独立检测成绩。',
        f'每20轮评价，共5个候选；按学习关系分支验证实例F1@4px、F1@8px、较早轮选中第{epoch}轮。几何分支使用同一前端与候选，不另挑更有利权重。阈值未按验证结果搜索。','',
        '## 原协议检测结果','', '|集合/连接|实例F1@2px|实例F1@4px|实例F1@8px|4px TP/FP/FN|片段F1@4px|空图误检|','|---|---:|---:|---:|---|---:|---:|']
    for split,data in [('train',train),('val',val)]:
        for arm,s in data.items():
            m=s['detection'];c=m['4']['instance']
            lines.append(f'|{split}/{arm}|{m["2"]["instance"]["f1"]:.2%}|{c["f1"]:.2%}|{m["8"]["instance"]["f1"]:.2%}|{c["tp"]}/{c["fp"]}/{c["fn"]}|{m["4"]["fragment"]["f1"]:.2%}|{s["empty_image_false_positive_instances"]}|')
    lines+=['','严格实例匹配要求可见片段数一致且全部片段满足双向距离、P95和端点约束。局部检到线不能自动视为整根实例检对。','',
        '## 局部覆盖与条件关联','', '|验证分支|预测点4px内比例|真值线4px覆盖率|','|---|---:|---:|']
    for arm,s in val.items():
        c=s['local_coverage4px'];lines.append(f'|{arm}|{c["precision"]:.2%}|{c["recall"]:.2%}|')
    t=totals
    lines+=['','上述点指标不检查身份，也不保证端点完整，只用于区分定位与组装问题。',
        f'给定人工线迹并可控切分的条件诊断：连续切分真配对候选覆盖 {t["consecutive_cut_pairs_in_candidates"]}/{t["consecutive_cut_pairs"]}；候选分类TP/FP/FN={t["pair_tp"]}/{t["pair_fp"]}/{t["pair_fn"]}，拒绝{t["rejected_pairs"]}/{t["candidate_pairs"]}。全局选择边中同根身份正确{t["correct_identity_links"]}/{t["selected_links"]}。',
        '这些使用人工片段坐标，绝非RGB端到端成绩；“同根正确”不等于连接了相邻片段，也不证明真实遮挡下连接可靠。可控切分没有遮挡RGB，只隔离关系问题。','',
        '## 与旧基线的关系和限制','',
        '旧增强/F1选模基线验证实例F1@4px：固定4段Bézier6.13%，16点折线5.22%。本轮同时改变前端、监督、局部裁剪和训练预算，不能将差值归因于单独一个模块。旧基线每图整图100次、6400次更新；本轮每图patch100次、800次更新。单种子且22图验证已反复开发，不能作为独立泛化结论。',
        '每像素单一方向/身份在密集交叉处有表达限制；相撞区域屏蔽监督。12px短路径过滤、80px候选范围、方向和横向筛选均可能漏掉真连接。图匹配允许不连接；未知缺口保留为同实例多个片段。微小/高响应桥接只是模型推断，非隐藏真值。',
        '现有误合并/错拆分统计只覆盖几何已匹配片段；若该统计为0，不能据此声称不存在串线。所有预测和逐图诊断保存，包含失败和空图。','',
        '## 完整性与文件','',
        f'受保护文件{audit["protected_count"]}份，训练前后哈希一致={audit["unchanged"]}。未改原人工标签，未安装升级环境包。',
        f'选中结果：`epoch_{epoch:03d}/val/`；两分支各22张叠加图，左人工、中预测、右黄人工/青预测。`rows.json`保存逐图指标与连接/短路径诊断；`summary.json`保存汇总；`conditional_manual_chunks.json`为条件诊断。',
        '`config.json`、`manifest.json`、`source/`、`history.jsonl`、各轮model.pt/relation.pt、`protected_before.json`、`audit.json`保存复核依据。训练程序本轮入口不支持中断续训，不应在已有目录直接重跑。','']
    (OUT/'实验报告.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'epoch':epoch,'val':val,'conditional':totals},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
