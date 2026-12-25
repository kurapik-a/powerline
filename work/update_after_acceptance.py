from pathlib import Path
import json,datetime
ROOT=Path(r'D:\DeepLearning\paper_work');OUT=Path((ROOT/'work/latest_acceptance_path.txt').read_text(encoding='utf-8'));stats=json.loads((OUT/'qa/summary.json').read_text(encoding='utf-8'))
readme=OUT/'README_验收结果.md';text=readme.read_text(encoding='utf-8');needle='主标签没有被自动修改。';insert='主标签没有被自动修改。\n\n第 76 张 `257_20240518_183215_2_0_2_1`，`c029` / 实例 ID 10：末端从约 `(318.22,517.88)` 返回 `(290,510)`，形成回折并与前面的线段自交。建议对照原图删除末尾回折点，或修正终点，再保存。';assert needle in text;readme.write_text(text.replace(needle,insert),encoding='utf-8')
plan={'status':'planned_not_executed','stage':'M2_curve_representation_comparison','input_candidate_snapshot':str(OUT),'quality_blocked_sample_indices':stats['issue_images'],'development_train_list':'splits/structure_passed_train.txt','validation_list':'splits/structure_passed_val.txt','test_policy':'No test labels used for tolerance, maximum segment count or model/config selection.','representations':{'polyline_uniform_arclength_points':[8,16,32,64],'fixed_piecewise_cubic_bezier_segments':[1,2,4,8],'adaptive_fit_diagonal_relative_tolerances':[.002,.004,.008]},'metrics':['bidirectional_curve_distance_mean','curve_distance_p95','max_curve_deviation','endpoint_error','effective_control_point_count','effective_segment_count'],'method_notes':['Same manually corrected centerlines for all representations.','No synthetic connection across unobserved gaps.','Report original pixels and normalized diagonal distance.','Existing recursive fit is greedy, not proven globally minimum K.','98 images passed current structural checks; physical instance validity not proven by those checks.'],'next_gate':'Fix samples 67 and 76, rerun acceptance, then freeze gold v1. Structural-passed subset may support preliminary development without declaring all 100 gold.'}
(OUT/'M2_下一步实验配置草案.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
p=ROOT/'研究进度与交接.md';s=p.read_text(encoding='utf-8-sig');now=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds');old=s.splitlines()[2];s=s.replace(old,'最后核对：'+now+'（北京时间）。下方最新进展优先于旧快照。',1)
latest=f'''## 最新进展：100 张已标完，本轮发现两处待修

- 本轮实际读取：100/100 均已保存、reviewed、training_ready；原定 train/val/test=64/22/14。
- 按图内实例 ID 聚合后共 {stats['instances']} 个实例、{stats['visible_fragments']} 个可见片段、{stats['bezier_pieces']} 段 Bézier。实例数只在图内计数，片段没有跨未知区间硬连接。
- 98 张通过格式和几何检查；第 67 张 c002 / ID 2 末尾回折，第 76 张 c029 / ID 10 末尾回折并自交，需对照原图修正。
- 新建只读候选导出：`{OUT}`。包括源标签副本、SHA-256、统一 instances/fragments 格式、原划分和排除明确问题的清单。
- 当前结构检查通过子集为 train/val/test=62/22/14。不能把“结构通过”宣称为所有导线语义归属、完整性均通过独立验收。
- 本轮没有修改复核主标签，源文件哈希检查一致。没有启动模型训练或执行 M2 表示对比。

**立即下一步：** 修正并保存上述两处 → 重新验收、冻结正式 gold v1 → 开展 M2（关键点数/固定段数/自适应分段的误差—参数量比较）→ 再做固定表示模型试训。M2 草案已保存在候选导出目录，测试 14 张不参与选参。

不要让用户重标剩余 2,032 张。不要覆盖人工标签，也不要在没有检查两处问题前称所有 100 张为最终合格金标准。

'''
marker='## 下一位接续者先看这里';assert marker in s;s=s.replace(marker,latest+marker,1);s=s.replace('## 当前文件状态','## 先前文件状态（19:59 快照，已被上方最新进展取代）',1);p.write_text(s,encoding='utf-8')
print('Handoff updated. Candidate snapshot:',OUT)
