from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class RiskStructure:
    structure_id: str
    label: str
    score: float
    candidate_type: str
    evidence: str
    matched_terms: list[str] = field(default_factory=list)


class RiskStructureDetector:
    """Detect reusable fraud risk structures without depending on exact script labels."""

    def detect(self, text: str) -> list[RiskStructure]:
        if not text.strip():
            return []

        detectors = (
            self._detect_off_platform_prepay,
            self._detect_unverified_identity_pressure,
            self._detect_sensitive_credential_request,
            self._detect_remote_control_request,
            self._detect_secret_online_investigation,
            self._detect_school_fee_pressure,
            self._detect_authority_investigation,
            self._detect_acquaintance_money_request,
            self._detect_financial_remote_operation,
            self._detect_loan_fee_trap,
            self._detect_account_mule,
            self._detect_task_advance_payment,
            self._detect_investment_lure,
            self._detect_game_private_trade,
            self._detect_romance_investment,
            self._detect_privacy_extortion,
            self._detect_private_account_collection,
        )
        structures = [item for detector in detectors for item in detector(text)]
        structures.sort(key=lambda item: item.score, reverse=True)
        return structures

    def _detect_off_platform_prepay(self, text: str) -> list[RiskStructure]:
        product = self._hits(text, ('酒店套餐', '房子', '租房', '房租', '房源', '门票', '机票', '演唱会票', '名酒', '套餐', '留房间', '留票'))
        channel = self._hits(text, ('内部价', '员工价', '内部员工价', '团购', '特殊渠道', '朋友渠道', '平台上没有', '不能走平台', '不走平台', '微信转', '私下'))
        payment = self._hits(text, ('先付', '定金', '订金', '押金', '尾款', '锁单', '锁定', '转账', '付款', '支付'))
        urgency = self._hits(text, ('今天', '今晚', '马上', '晚了', '只剩', '名额', '截止', '放掉'))
        if channel and payment and (product or urgency):
            return [
                RiskStructure(
                    structure_id='off_platform_prepay',
                    label='脱离平台预付款',
                    score=0.58 + (0.04 if product else 0.0) + (0.04 if urgency else 0.0),
                    candidate_type='虚假购物服务类诈骗',
                    evidence='检测到商品/服务交易中脱离官方平台并要求预付款。',
                    matched_terms=self._dedupe([*product, *channel, *payment, *urgency]),
                )
            ]
        return []

    def _detect_secret_online_investigation(self, text: str) -> list[RiskStructure]:
        case_terms = self._hits(text, ('名下手机号', '手机号卷入', '卷入', '跨境诈骗案', '诈骗案', '涉案', '案件'))
        procedure = self._hits(text, ('线上调查', '配合调查', '找一个没人打扰', '关闭通话记录', '关闭通知', '案件涉密', '涉密'))
        threat = self._hits(text, ('妨碍调查', '按妨碍调查处理', '不能联系家属', '再联系家属', '不是解释的时候', '现在不是解释的时候'))
        if case_terms and procedure and threat:
            return [
                RiskStructure(
                    structure_id='secret_online_investigation',
                    label='涉案线上调查保密威胁',
                    score=0.70,
                    candidate_type='冒充公检法人员诈骗',
                    evidence='检测到涉案/诈骗案名义下的线上调查、保密隔离和妨碍调查威胁结构。',
                    matched_terms=self._dedupe([*case_terms, *procedure, *threat]),
                )
            ]
        return []

    def _detect_school_fee_pressure(self, text: str) -> list[RiskStructure]:
        identity = self._hits(text, ('老师', '班主任', '陈老师', '学校', '家长', '孩子'))
        activity = self._hits(text, ('竞赛', '比赛', '报名', '资料审核', '审核费', '报名费'))
        payment = self._hits(text, ('交费', '交钱', '扫码', '扫群里的码', '群里的码', '补票据', '资料审核费'))
        pressure = self._hits(text, ('快截止', '截止', '名额有限', '通知比较急', '不要耽误', '其他家长都已经交了', '都已经交了'))
        if identity and activity and payment and pressure:
            return [
                RiskStructure(
                    structure_id='school_fee_pressure',
                    label='冒充老师竞赛报名收费催促',
                    score=0.68,
                    candidate_type='冒充领导、熟人类诈骗',
                    evidence='检测到冒充老师或学校活动报名收费，并通过截止、名额有限或其他家长已交进行催促。',
                    matched_terms=self._dedupe([*identity, *activity, *payment, *pressure]),
                )
            ]
        return []

    def _detect_unverified_identity_pressure(self, text: str) -> list[RiskStructure]:
        identity = self._hits(text, ('客服', '老师', '领导', '经理', '房东', '民警', '银行工作人员', '军人', '主播', '管理员'))
        unverifiable = self._hits(text, ('不能见面', '不方便视频', '不方便接电话', '先别问', '不要告诉家人', '保密', '换号', '新账号', '临时账号'))
        pressure = self._hits(text, ('马上', '立即', '尽快', '今天必须', '名额有限', '逾期', '影响征信', '封号', '起诉', '冻结'))
        money_or_sensitive = self._hits(text, ('转账', '付款', '验证码', '银行卡', '密码', '押金', '保证金', '定金', '账户'))
        if identity and unverifiable and (pressure or money_or_sensitive):
            return [
                RiskStructure(
                    structure_id='unverified_identity_pressure',
                    label='身份不可核实并施压操作',
                    score=0.58 + (0.06 if money_or_sensitive else 0.0),
                    candidate_type='冒充领导、熟人类诈骗',
                    evidence='检测到对方身份不可核实，同时伴随保密、催促或资金/敏感信息操作要求。',
                    matched_terms=self._dedupe([*identity, *unverifiable, *pressure, *money_or_sensitive]),
                )
            ]
        return []

    def _detect_sensitive_credential_request(self, text: str) -> list[RiskStructure]:
        credential = self._hits(text, ('验证码', '支付密码', '银行卡密码', '登录密码', '短信码', '动态码', '人脸识别', '身份证', '银行卡号'))
        context = self._hits(text, ('客服', '退款', '理赔', '账户异常', '医保', '银行', '核验', '认证', '取消扣费', '百万保障', '关闭服务'))
        operation = self._hits(text, ('发给我', '告诉我', '输入', '填一下', '共享屏幕', '远程', '链接', 'App', '网页'))
        if credential and context and operation:
            candidate = '冒充网购客服诈骗'
            if self._hits(text, ('医保', '银行工作人员', '银行客服', '社保', '征信', '账户异常', '百万保障')):
                candidate = '冒充银行工作人员诈骗'
            return [
                RiskStructure(
                    structure_id='sensitive_credential_request',
                    label='索要验证码/密码/银行卡敏感信息',
                    score=0.68,
                    candidate_type=candidate,
                    evidence='检测到在客服、账户或理赔场景中索要验证码、密码、银行卡等敏感信息。',
                    matched_terms=self._dedupe([*credential, *context, *operation]),
                )
            ]
        return []

    def _detect_remote_control_request(self, text: str) -> list[RiskStructure]:
        remote = self._hits(text, ('屏幕共享', '共享屏幕', '远程控制', '远程协助', '会议软件', '会议号', '腾讯会议', '下载App', '下载软件'))
        account = self._hits(text, ('银行卡', '支付账户', '余额', '验证码', '密码', '医保', '银行', '退款', '扣费', '安全账户'))
        instruction = self._hits(text, ('我教你', '按我说的', '不要挂断', '不要退出', '线上办理', '核验', '清查', '关闭'))
        if remote and account and instruction:
            candidate = '冒充银行工作人员诈骗'
            if self._hits(text, ('公安', '警察', '涉案', '洗钱', '安全账户')):
                candidate = '冒充公检法人员诈骗'
            return [
                RiskStructure(
                    structure_id='remote_control_request',
                    label='远程控制/屏幕共享操作账户',
                    score=0.70,
                    candidate_type=candidate,
                    evidence='检测到通过远程控制或屏幕共享引导用户操作账户或敏感信息。',
                    matched_terms=self._dedupe([*remote, *account, *instruction]),
                )
            ]
        return []

    def _detect_authority_investigation(self, text: str) -> list[RiskStructure]:
        authority = self._hits(text, ('公安', '警察', '派出所', '检察', '法院', '反诈中心', '协查', '调查'))
        threat = self._hits(text, ('涉嫌', '涉案', '洗钱', '诈骗案', '通缉', '冻结', '妨碍调查', '资金来源'))
        operation = self._hits(text, ('保密', '视频会议', '远程笔录', '安全账户', '核查账户', '资产清查', '银行卡流水', '转到'))
        if authority and threat and operation:
            return [
                RiskStructure(
                    structure_id='authority_investigation',
                    label='冒充权威机关调查',
                    score=0.68,
                    candidate_type='冒充公检法人员诈骗',
                    evidence='检测到冒充权威机关调查、保密或资金核查结构。',
                    matched_terms=self._dedupe([*authority, *threat, *operation]),
                )
            ]
        return []

    def _detect_acquaintance_money_request(self, text: str) -> list[RiskStructure]:
        identity = self._hits(text, ('总', '经理', '主任', '老师', '老周', '老李', '老王', '亲戚', '朋友', '客户', '供应商'))
        verify_block = self._hits(text, ('不方便接电话', '不方便语音', '正在开会', '陪客户', '在医院', '先别问', '别在群里说'))
        money = self._hits(text, ('转', '垫', '付款', '打款', '账户', '接待款', '招待费', '资料费', '报名费', '医药费', '财务流程'))
        if identity and verify_block and money:
            return [
                RiskStructure(
                    structure_id='acquaintance_money_request',
                    label='熟人身份无法核实并要求付款',
                    score=0.64,
                    candidate_type='冒充领导、熟人类诈骗',
                    evidence='检测到熟人/领导/老师身份下无法核实身份并要求付款。',
                    matched_terms=self._dedupe([*identity, *verify_block, *money]),
                )
            ]
        return []

    def _detect_financial_remote_operation(self, text: str) -> list[RiskStructure]:
        institution = self._hits(text, ('银行', '医保', '社保', '金融客服', '支付账户', '信用账户', '保障服务', '自动扣费'))
        remote = self._hits(text, ('会议软件', '会议号', '远程', '屏幕共享', '线上处理', '我教您', '指导您'))
        sensitive = self._hits(text, ('银行卡', '支付密码', '输入密码', '余额', '验证码', '核验'))
        if institution and remote and sensitive:
            return [
                RiskStructure(
                    structure_id='financial_remote_operation',
                    label='金融/医保远程操作账户',
                    score=0.66,
                    candidate_type='冒充银行工作人员诈骗',
                    evidence='检测到金融、医保或支付账户场景中的远程操作和敏感信息核验。',
                    matched_terms=self._dedupe([*institution, *remote, *sensitive]),
                )
            ]
        return []

    def _detect_loan_fee_trap(self, text: str) -> list[RiskStructure]:
        loan = self._hits(text, ('贷款', '备用金', '额度', '放款', '平台钱包', '提现'))
        obstacle = self._hits(text, ('冻结', '认证失败', '风险拦截', '流水', '信用修复', '通道'))
        fee = self._hits(text, ('保证金', '认证账户', '手续费', '保障', '转入', '返还', '返到'))
        if loan and obstacle and fee:
            return [
                RiskStructure(
                    structure_id='loan_fee_trap',
                    label='贷款放款前收费',
                    score=0.66,
                    candidate_type='网络贷款诈骗',
                    evidence='检测到贷款放款前以认证、流水或解冻为由收费。',
                    matched_terms=self._dedupe([*loan, *obstacle, *fee]),
                )
            ]
        return []

    def _detect_account_mule(self, text: str) -> list[RiskStructure]:
        account = self._hits(text, ('收款码', '账户', '支付宝', '银行卡', '个人通道', '个人账户'))
        flow = self._hits(text, ('走账', '收几笔', '客户款', '转出去', '转到指定账户', '按表格', '按指令', '结算'))
        reward = self._hits(text, ('日薪', '佣金', '八百', '六百', '工资', '兼职'))
        if account and flow and reward:
            return [
                RiskStructure(
                    structure_id='account_mule',
                    label='个人账户代收代转',
                    score=0.68,
                    candidate_type='银行卡租借、跑分类诈骗',
                    evidence='检测到个人账户代收、过账并转出的跑分结构。',
                    matched_terms=self._dedupe([*account, *flow, *reward]),
                )
            ]
        return []

    def _detect_task_advance_payment(self, text: str) -> list[RiskStructure]:
        task = self._hits(text, ('任务', '派单', '关注', '收藏', '刷单', '连单', '新人任务', '优质单'))
        reward = self._hits(text, ('佣金', '返本金', '返', '收益', '提现'))
        advance = self._hits(text, ('垫付', '拍下', '补齐', '支付', '商品金额', '本金退不了'))
        if task and reward and advance:
            return [
                RiskStructure(
                    structure_id='task_advance_payment',
                    label='任务返利预付款',
                    score=0.64,
                    candidate_type='兼职刷单诈骗',
                    evidence='检测到任务返利、佣金和先垫付结构。',
                    matched_terms=self._dedupe([*task, *reward, *advance]),
                )
            ]
        return []

    def _detect_investment_lure(self, text: str) -> list[RiskStructure]:
        investment = self._hits(text, ('投资', '套利', '炒股', '点位', '跟单', '平台', '项目'))
        profit = self._hits(text, ('收益', '保底', '提现', '稳赚', '翻倍', '收益截图', '老师'))
        money = self._hits(text, ('充值', '入金', '投', '五千', '五万', '注册'))
        if investment and profit and money:
            return [
                RiskStructure(
                    structure_id='investment_lure',
                    label='虚假投资收益诱导',
                    score=0.66,
                    candidate_type='虚假网络投资理财类诈骗',
                    evidence='检测到投资平台、高收益承诺和入金诱导结构。',
                    matched_terms=self._dedupe([*investment, *profit, *money]),
                )
            ]
        return []

    def _detect_game_private_trade(self, text: str) -> list[RiskStructure]:
        game = self._hits(text, ('游戏', '账号', '号', '装备', '皮肤', '代练', '段位', '打手', '解封', '申诉', '换绑'))
        private = self._hits(text, ('官方太慢', '官方申诉', '内部快', '内部处理', '私下', '私单', '工作室', '进群', '担保客服', '低价渠道', '走平台就不收'))
        fee = self._hits(text, ('押金', '保证金', '保护费', '解冻', '封号', '付费', '先交', '服务费'))
        evasion = self._hits(text, ('备注', '别写', '资料费', '资料', '不要写'))
        if game and (private or fee) and fee:
            return [
                RiskStructure(
                    structure_id='game_private_trade',
                    label='游戏私下交易收费',
                    score=0.64 + (0.04 if evasion else 0.0),
                    candidate_type='网络游戏产品虚假交易类诈骗',
                    evidence='检测到游戏场景中绕开官方平台并收取押金、保证金或保护费。',
                    matched_terms=self._dedupe([*game, *private, *fee, *evasion]),
                )
            ]
        return []

    def _detect_romance_investment(self, text: str) -> list[RiskStructure]:
        romance = self._hits(text, ('交往', '未来', '存款', '家人', '孩子', '见面', '聊天', '亲近', '规划', '最亲近', '相信我'))
        avoidance = self._hits(text, ('身份特殊', '不方便视频', '不能公开', '见面要等', '休假', '调休', '岗位特殊', '单位管得严'))
        money = self._hits(text, ('投资', '项目', '账户', '充值', '买黄金', '寄', '收益', '内部', '平台里面', '先投一点', '认购'))
        isolation = self._hits(text, ('别问', '不要告诉', '不能告诉', '阻止我们', '不理解', '别人掺和', '问孩子'))
        if romance and avoidance and money:
            return [
                RiskStructure(
                    structure_id='romance_investment',
                    label='情感关系叠加投资/资金操作',
                    score=0.66 + (0.05 if isolation else 0.0),
                    candidate_type='婚恋、交友类诈骗',
                    evidence='检测到情感铺垫、无法见面和投资/资金操作诱导结构。',
                    matched_terms=self._dedupe([*romance, *avoidance, *money, *isolation]),
                )
            ]
        return []

    def _detect_privacy_extortion(self, text: str) -> list[RiskStructure]:
        privacy = self._hits(text, ('视频', '照片', '通讯录', '联系人', '裸聊'))
        threat = self._hits(text, ('发给', '群发', '单位群', '家人', '报警', '挂断'))
        money = self._hits(text, ('转', '保证金', '删除费', '给钱', '屏幕共享'))
        if privacy and threat and money:
            return [
                RiskStructure(
                    structure_id='privacy_extortion',
                    label='隐私材料威胁勒索',
                    score=0.70,
                    candidate_type='裸聊敲诈类诈骗',
                    evidence='检测到私密材料或通讯录威胁并索要钱款。',
                    matched_terms=self._dedupe([*privacy, *threat, *money]),
                )
            ]
        return []

    def _detect_private_account_collection(self, text: str) -> list[RiskStructure]:
        account = self._hits(text, ('个人账户', '私人账户', '个人收款码', '私人二维码', '支付宝账号', '银行卡收款', '扫码转账'))
        bypass = self._hits(text, ('不要走平台', '不走平台', '私下', '备注不要写', '分开转', '走我这边', '内部通道'))
        purpose = self._hits(text, ('付款', '定金', '押金', '保证金', '尾款', '解冻费', '认证费', '手续费', '充值', '入金'))
        if account and (bypass or purpose):
            return [
                RiskStructure(
                    structure_id='private_account_collection',
                    label='个人账户收款/代收代转',
                    score=0.62 + (0.04 if bypass else 0.0),
                    candidate_type='银行卡租借、跑分类诈骗',
                    evidence='检测到通过个人账户、私人二维码或绕开平台进行收款/转账。',
                    matched_terms=self._dedupe([*account, *bypass, *purpose]),
                )
            ]
        return []

    @staticmethod
    def _hits(text: str, terms: tuple[str, ...]) -> list[str]:
        return [term for term in terms if term in text]

    @staticmethod
    def _dedupe(values: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            result.append(value)
        return result
