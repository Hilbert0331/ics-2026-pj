import sys
import json
import struct

# --- 常量定义 ---
AOK,HLT,ADR,INS=1,2,3,4

RAX,RCX,RDX,RBX,RSP,RBP,RSI,RDI=0,1,2,3,4,5,6,7
R8,R9,R10,R11,R12,R13,R14,RNONE=8,9,10,11,12,13,14,15

I_HALT,I_NOP,I_RRMOVQ,I_IRMOVQ=0,1,2,3
I_RMMOVQ,I_MRMOVQ,I_ALU,I_JMP=4,5,6,7
I_CALL,I_RET,I_PUSHQ,I_POPQ=8,9,10,11

class Y86Simulator:
    def __init__(self,mem_size=8192):
        self.REG_NAMES={
            0:"rax",1:"rcx",2:"rdx",3:"rbx",4:"rsp",5:"rbp",6:"rsi",7:"rdi",
            8:"r8",9:"r9",10:"r10",11:"r11",12:"r12",13:"r13",14:"r14"
        }
        self.mem_size=mem_size
        self.memory=bytearray(mem_size)
        self.PC=0
        self.STAT=AOK

        self.REG={i:0 for i in range(15)}
        self.REG[RNONE]=0

        self.CC={"ZF":1,"SF":0,"OF":0}

        # CPU 内部暂存器 / 数据通路状态变量 (用于在多周期状态机的各阶段间传递当前指令的数据)
        self.icode=I_NOP
        self.ifun=0
        self.rA=RNONE
        self.rB=RNONE
        self.valC=0
        self.valP=0
        self.valA=0
        self.valB=0
        self.valE=0
        self.valM=0
        self.Cnd=False

        self.trace=[]

    # ---------------- 辅助方法 ----------------
    def to_signed64(self,val):
        """将无符号 64 位整数截断并转换为有符号补码整数"""
        val=val&0xFFFFFFFFFFFFFFFF
        if val&0x8000000000000000:
            val-=0x10000000000000000
        return val

    def sign_extend(self,val,bits=64):
        """将指定位数的无符号整数转换为补码有符号整数"""
        sign_bit=1<<(bits-1)
        return (val&(sign_bit-1))-(val&sign_bit)

    def uint64(self,val):
        """将数值截断为 64 位无符号整数"""
        return val&0xFFFFFFFFFFFFFFFF

    def read_mem(self,addr,size):
        """从指定内存地址读取指定字节数的数据，若地址越界则触发 ADR 异常"""
        if addr<0 or addr+size>self.mem_size:
            self.STAT=ADR
            return 0
        data=self.memory[addr:addr+size]
        if size==1:
            return data[0]
        elif size==8:
            return struct.unpack('<Q',data)[0]
        return 0

    def write_mem(self,addr,size,val):
        """将数据写入指定的内存地址，若地址越界则触发 ADR 异常"""
        if addr<0 or addr+size>self.mem_size:
            self.STAT=ADR
            return
        if size==8:
            self.memory[addr:addr+size]=struct.pack('<Q',self.uint64(val))

    def check_cond(self,ifun):
        """根据当前条件码寄存器，判断跳转或条件传送是否满足"""
        zf,sf,of=self.CC["ZF"],self.CC["SF"],self.CC["OF"]
        if ifun==0:return True
        if ifun==1:return (sf^of)|zf
        if ifun==2:return sf^of
        if ifun==3:return zf
        if ifun==4:return not zf
        if ifun==5:return not (sf^of)
        if ifun==6:return not (sf^of) and not zf
        return False

    # ---------------- 核心 FSM 逻辑 ----------------

    def fetch(self):
        """
        取指阶段 (Fetch)
        对应 CS:APP 中 SEQ 的取指模块：以 PC 为地址从指令存储器读取一条指令的编码，
        并把这条指令"拆"成后续各阶段要用的字段，同时算出下一条指令的地址 valP。

        整体设计思路：
        Y86-64 的指令长度不固定（1 字节 / 2 字节 / 9 字节 / 10 字节），所以取指阶段
        必须"边读边决定还要读多少"：
          - 第 1 个字节固定存在，高 4 位是 icode（指令大类），低 4 位是 ifun（功能码）；
          - 是否需要"寄存器指示符字节"(need_regids) 和"8 字节常数字段"(need_valC)
            完全由 icode 决定（这就是教材里 need_regids / need_valC 两张表）；
          - 每多读一个字段，就把地址偏移 addr 往后推，最后 addr 就是 valP。

        各字段含义：
          - icode: 指令类型（0~B 共 12 种，对应 halt/nop/rrmovq/irmovq/...）
          - ifun : 同一大类内的细分功能（如 OPq 的 add/sub/and/xor，jXX 的 7 种条件）
          - rA/rB: 寄存器指示符字节拆出的两个 4 位寄存器编号（F 表示 RNONE，无寄存器）
          - valC : 8 字节立即数/目标地址（小端序存储）
          - valP : PC + 本条指令长度，即"顺序执行时的下一条指令地址"

        异常处理：
          - 取指地址越界 -> STAT=ADR（地址错误），模拟器停机；
          - icode 不在合法范围内 -> STAT=INS（非法指令）；
          - 取到 halt -> STAT=HLT，正常停机。
        这三种状态一旦设置就直接 return，不再继续解析后面的字段。
        """

        # 0. 先做 PC 越界检查：PC 不在 [0, mem_size) 内说明取指地址非法，置 ADR 后返回
        if self.PC<0 or self.PC>=self.mem_size:
            self.STAT=ADR
            return

        # 1. 读指令的第一个字节（任何合法指令都至少有这 1 个字节）
        byte0=self.read_mem(self.PC,1)
        if self.STAT!=AOK:return  # 读内存时可能触发 ADR，直接返回不再解析

        # 第一个字节的高 4 位是 icode（指令代码），低 4 位是 ifun（指令功能码）。
        # 例如 0x60 -> icode=6(OPq), ifun=0(addq)；0x30 -> icode=3(irmovq), ifun=0
        self.icode=byte0>>4
        self.ifun=byte0&0x0F

        # 2. 验证 icode 合法性；halt 指令停机
        # Y86-64 只定义了 0x0(halt) ~ 0xB(popq) 共 12 个 icode，其余编码属于非法指令
        if self.icode<I_HALT or self.icode>I_POPQ:
            self.STAT=INS
            return
        # halt 不需要任何后续字段，取到它就表示程序正常结束，置 HLT 直接返回
        if self.icode==I_HALT:
            self.STAT=HLT
            return

        # 3. 根据 icode 判断本指令的字节布局（对应教材图 4-18 的指令编码表）
        # need_reg：是否需要"寄存器指示符字节"（1 字节，含 rA:rB 两个 4 位字段）。
        #   rrmovq/cmovXX、OPq、pushq、popq 需要指定寄存器；
        #   irmovq/rmmovq/mrmovq 虽然带常数，但也需要寄存器字节（irmovq 的 rA 固定为 F）。
        need_reg=self.icode in (I_RRMOVQ,I_IRMOVQ,I_RMMOVQ,I_MRMOVQ,
                                I_ALU,I_PUSHQ,I_POPQ)
        # need_valC：是否需要"8 字节常数字段"。
        #   irmovq（立即数）、rmmovq/mrmovq（地址偏移量 D）、jXX/call（跳转目标地址）。
        need_valC=self.icode in (I_IRMOVQ,I_RMMOVQ,I_MRMOVQ,
                                 I_JMP,I_CALL)

        # addr 是"当前正在读取的位置"的游标，读完第 1 个字节后从 PC+1 开始
        addr=self.PC+1

        # 4. 读取寄存器指示符字节（若需要）
        # 先默认置为 RNONE，这样后面阶段不用判断"本条指令有没有 rA/rB"，
        # 凡是不需要寄存器的指令天然读到 RNONE（编号 0xF），写回时会被跳过。
        self.rA=RNONE
        self.rB=RNONE
        if need_reg:
            reg_byte=self.read_mem(addr,1)
            if self.STAT!=AOK:return  # 越界保护
            self.rA=reg_byte>>4       # 高 4 位是 rA
            self.rB=reg_byte&0x0F     # 低 4 位是 rB
            addr+=1                   # 游标后移 1 字节

        # 5. 读取 8 字节常数 valC（若需要）
        # valC 对 irmovq 是立即数，对 rmmovq/mrmovq 是内存偏移量 D，
        # 对 jXX/call 是绝对跳转目标。内存中按小端序存放，
        # sign_extend 在这里等价于按补码解释为 64 位有符号数（read_mem 读出的是无符号数）。
        self.valC=0
        if need_valC:
            self.valC=self.sign_extend(self.read_mem(addr,8),64)
            if self.STAT!=AOK:return  # 越界保护
            addr+=8                   # 游标后移 8 字节

        # 6. 计算下一条指令地址 valP = PC + 本指令长度
        # 此时 addr 游标恰好走过了本条指令的全部字节，所以它就是 valP。
        # 注意：valP 只是"顺序流的下一条"，最终 PC 是否取 valP 由 update_pc 决定
        # （call/jXX 成功时取 valC，ret 取 valM）。
        self.valP=addr

    def decode(self):
        """
        译码阶段 (Decode)
        对应 SEQ 的译码+寄存器文件读端口：根据 icode 决定"这条指令要读哪两个寄存器"
        （源寄存器 srcA、srcB），然后从寄存器文件读出它们的值 valA、valB，
        供后续执行/访存阶段使用。

        为什么源寄存器不是简单地等于 rA、rB？
        因为 Y86-64 有些指令会"隐式"使用 %rsp：
          - pushq/call 要把 %rsp 减 8（栈向下增长），所以 %rsp 是它们的一个源；
          - popq/ret 要读 %rsp 指向的栈顶并把它加 8，所以 %rsp 是它们唯一的源。
        这正是教材里译码阶段 srcA/srcB 的 HCL 选择逻辑：
          srcA: rrmovq/rmmovq/OPq/pushq -> rA；popq/ret -> RSP；其余 -> RNONE
          srcB: OPq/rmmovq/mrmovq -> rB；pushq/popq/call/ret -> RSP；其余 -> RNONE

        各指令读出的值用来干什么：
          - valA: rrmovq/OPq 的第一个操作数；rmmovq/pushq 要写入内存的数据；
                  popq/ret 时 = 旧栈顶地址（%rsp 原值）。
          - valB: OPq 的第二个操作数；rmmovq/mrmovq 的基址寄存器值；
                  pushq/popq/call/ret 时 = %rsp，供执行阶段做 ±8 运算。

        src 为 RNONE 时读出 0：
        不需要该操作数的指令（如 irmovq、jXX、call 的 valA）读到一个"无害的 0"，
        这样后续阶段可以统一处理，不必为每条指令特判。
        """
        # 先初始化为 RNONE（编号 0xF），表示"默认不读任何寄存器"
        srcA=RNONE
        srcB=RNONE

        # 1. 根据 icode 确定 srcA / srcB（教材译码阶段的寄存器选择逻辑）
        # srcA：rrmovq(=cmovXX)、rmmovq、OPq、pushq 用指令中显式给出的 rA
        if self.icode in (I_RRMOVQ,I_RMMOVQ,I_ALU,I_PUSHQ):
            srcA=self.rA
        # popq、ret 隐式地从栈顶弹出，栈顶地址来自 %rsp，所以 srcA = RSP
        elif self.icode in (I_POPQ,I_RET):
            srcA=RSP

        # srcB：OPq、rmmovq、mrmovq 用 rB（分别是第二源操作数 / 基址寄存器）
        if self.icode in (I_ALU,I_RMMOVQ,I_MRMOVQ):
            srcB=self.rB
        # 四条栈相关指令都要对 %rsp 做 ±8，%rsp 作为 ALU 的 B 输入
        elif self.icode in (I_PUSHQ,I_POPQ,I_CALL,I_RET):
            srcB=RSP

        # 2. 读取寄存器文件；dict.get 使得 src 为 RNONE 时自然得到 0。
        # 注意时序：pushq %rsp 时，valA 在这里读到的是"压栈之前"的旧 %rsp，
        # 压入栈的正是这个旧值；%rsp 的更新（-8）发生在执行/写回阶段，
        # 因此本阶段先读、写回阶段后写，不会产生冲突。
        self.valA=self.REG.get(srcA,0)
        self.valB=self.REG.get(srcB,0)

    def execute(self):
        """
        执行阶段 (Execute)
        对应 SEQ 的 ALU + 条件码寄存器 + 条件判断逻辑，做三件事：
          1) 为 ALU 选择两个输入 aluA、aluB（教材中 ALU A / ALU B 的多路选择）；
          2) 让 ALU 按 alufun 计算，结果存入 valE；若是 OPq 还要更新条件码 CC；
          3) 对 jXX 和 cmovXX 计算"条件是否成立"的标志 Cnd。

        aluA/aluB 为什么这样选（教材图 4-21/4-22）：
          ALU 是一个"万能加法器+逻辑单元"，所有指令都复用它：
            - rrmovq/cmovXX：要计算 valA+0，
              所以 aluA=valA, aluB=0，valE=valA，相当于"用 ALU 当数据通路"做传送；
            - OPq：aluA=valA(rA 的值), aluB=valB(rB 的值)，计算 valB OP valA；
            - irmovq：aluA=valC, aluB=0，valE=valC，把立即数"透传"到写回阶段；
            - rmmovq/mrmovq：aluA=valC(偏移量 D), aluB=valB(基址)，
              valE=valB+valC 得到有效地址（基址+偏移寻址）；
            - call/pushq：栈向下增长，先 %rsp-8，所以 aluA=-8, aluB=valB(=%rsp)；
            - ret/popq：弹栈后 %rsp+8，所以 aluA=+8, aluB=valB(=%rsp)。
          因此 call/pushq/popq/ret 的 valE 就是"新的 %rsp 值"，写回阶段写回 %rsp。

        条件码什么时候更新：
          只有 OPq（I_ALU）会设置 ZF/SF/OF；irmovq、传送、访存、跳转都不动 CC。
          这保证了"jXX 用的是最近一条 OPq 留下的条件码"。
          - ZF（零标志）：结果为 0 置 1；
          - SF（符号标志）：结果最高位（负数）置 1；
          - OF（溢出标志）：仅加减可能溢出——
              addq: 两操作数同号且结果异号 -> 溢出；
              subq(b-a): 等价于 b+(-a)，a、b 异号且结果与 b 异号 -> 溢出；
              andq/xorq：逻辑运算永不溢出，OF=0。

        有符号/无符号的处理：
          Python 整数无限精度，必须先用 to_signed64 把 64 位无符号解释成补码有符号数
          才能正确判断符号和溢出；计算结果再用 uint64 截回 64 位存储，
          模拟硬件的"截断到 64 位"行为。

        Cnd 的作用：
          Cnd 由 ifun（7 种条件：无条件/le/l/e/ne/ge/g）和当前 CC 共同决定，
          jXX 在 update_pc 阶段根据 Cnd 决定跳不跳，cmovXX 在写回阶段根据 Cnd
          决定写不写——这就是"条件传送不产生分支"的实现方式。
        """
        self.valE=0
        self.Cnd=False

        aluA=0
        aluB=0

        # 2. 选择 ALU 的两个操作数（对应教材中 aluA / aluB 的 HCL 选择表）
        # rrmovq(cmovXX) 与 OPq：A 输入取第一个源操作数 valA
        if self.icode in (I_RRMOVQ,I_ALU):
            aluA=self.valA
        # irmovq / rmmovq / mrmovq：A 输入取常数 valC（立即数或偏移量 D）
        elif self.icode in (I_IRMOVQ,I_RMMOVQ,I_MRMOVQ):
            aluA=self.valC
        # call / pushq：栈向下增长，新栈顶 = %rsp - 8
        elif self.icode in (I_CALL,I_PUSHQ):
            aluA=-8
        # ret / popq：弹栈，新栈顶 = %rsp + 8
        elif self.icode in (I_RET,I_POPQ):
            aluA=8

        # B 输入：需要"基址/%rsp/第二操作数"的指令取 valB
        if self.icode in (I_RMMOVQ,I_MRMOVQ,I_ALU,
                          I_CALL,I_PUSHQ,I_RET,I_POPQ):
            aluB=self.valB
        # 纯传送类（rrmovq/irmovq）B 输入取 0，使 valE = aluA + 0 = aluA
        elif self.icode in (I_RRMOVQ,I_IRMOVQ):
            aluB=0

        # 3. ALU 运算；只有 OPq 需要按 ifun 区分运算类型并更新条件码
        if self.icode==I_ALU:
            # 先转成有符号数，方便判断符号位与溢出
            a=self.to_signed64(aluA)
            b=self.to_signed64(aluB)
            if self.ifun==0:      # addq：r = b + a
                res=self.uint64(b+a)
                r=self.to_signed64(res)
                # 溢出规则：两正相加得负，或两负相加得正（同号输入、异号输出）
                of=((a<0)==(b<0)) and ((r<0)!=(a<0))
            elif self.ifun==1:    # subq：r = b - a
                res=self.uint64(b-a)
                r=self.to_signed64(res)
                # 溢出规则：a、b 异号，且结果符号与被减数 b 不同
                of=((a<0)!=(b<0)) and ((r<0)!=(b<0))
            elif self.ifun==2:    # andq：按位与，不会产生算术溢出
                res=self.uint64(aluB&aluA)
                r=self.to_signed64(res)
                of=False
            elif self.ifun==3:    # xorq：按位异或，不会产生算术溢出
                res=self.uint64(aluB^aluA)
                r=self.to_signed64(res)
                of=False
            else:
                res=0
                r=0
                of=False
            self.valE=res
            # 更新条件码：ZF=结果是否为 0；SF=结果符号位；OF=是否溢出
            self.CC["ZF"]=1 if r==0 else 0
            self.CC["SF"]=1 if r<0 else 0
            self.CC["OF"]=1 if of else 0
        else:
            # 非 OPq：ALU 固定做加法 valE = aluB + aluA，
            # 涵盖地址计算、栈指针 ±8、以及 rrmovq/irmovq 的"加 0 透传"
            self.valE=self.uint64(aluB+aluA)

        # 4. 条件判断（jXX 与 cmovXX 共用同一套 Cnd 逻辑）
        # jXX 在 update_pc 中用 Cnd 选择 valC/valP；cmovXX 在 write_back 中用 Cnd 决定是否写回
        if self.icode in (I_JMP,I_RRMOVQ):
            self.Cnd=bool(self.check_cond(self.ifun))

    def memory_stage(self):
        """
        访存阶段 (Memory)
        对应 SEQ 的数据存储器端口：只有"存储/加载/栈操作"指令真正碰内存，
        其余指令在此阶段什么都不做（直通）。

        访存地址 addr 的选择（教材 mem_addr 逻辑）：
          - rmmovq/pushq/call（写）和 mrmovq（读）：地址用执行阶段算出的 valE
            （rmmovq/mrmovq 是"基址+偏移"的有效地址；pushq/call 是减 8 后的新栈顶）；
          - popq/ret（读）：地址用 valA——也就是译码阶段读出的"旧 %rsp"，
            因为弹栈要从"当前栈顶"读数据，而不是从 +8 之后的新栈顶读。
            这是 popq/ret 与 pushq/call 地址来源不同的关键原因。

        写内存的三条指令及其写入的数据（mem_data 逻辑）：
          - rmmovq rA, D(rB)：把 rA 的值 valA 写入内存（寄存器 -> 内存）；
          - pushq rA：把 valA（rA 的值）压入新栈顶；
          - call Dest：把返回地址 valP（call 的下一条指令地址）压栈——
            这正是 ret 之后能回到调用点的原理。

        读内存的三条指令：
          - mrmovq D(rB), rA：从有效地址读 8 字节到 valM，稍后写回 rA；
          - popq rA：从旧栈顶读 8 字节到 valM，稍后写回 rA；
          - ret：从旧栈顶读出返回地址到 valM，update_pc 用它设置 PC。

        小端序与异常：
          所有 8 字节访问都由 read_mem/write_mem 完成小端序转换；
          地址越界时它们会把 STAT 置为 ADR，模拟器在本周期结束后停机，
          与真实机器"访存异常"的语义一致。
        """
        self.valM=0  # 默认不读内存时 valM 为 0，保证后续阶段拿到确定值

        addr=0
        # 1. 确定访存地址（教材 mem_addr 选择逻辑）
        # rmmovq/mrmovq 的有效地址、pushq/call 的新栈顶，都是执行阶段算出的 valE
        if self.icode in (I_RMMOVQ,I_PUSHQ,I_CALL,I_MRMOVQ):
            addr=self.valE
        # popq/ret 要从"旧栈顶"取数据，用译码阶段保存的 valA（旧 %rsp）
        elif self.icode in (I_POPQ,I_RET):
            addr=self.valA

        # 2. 写内存（教材 mem_write：仅 rmmovq/pushq/call 三条指令写内存）
        if self.icode==I_RMMOVQ:
            # rmmovq rA, D(rB)：内存[valB+valC] <- rA 的值
            self.write_mem(addr,8,self.valA)
        elif self.icode==I_PUSHQ:
            # pushq rA：先把 %rsp-8（执行阶段已算入 valE），再把 rA 的值写入新栈顶。
            # 若 rA 就是 %rsp，写入的是译码阶段读到的旧值（符合 Y86-64 语义）
            self.write_mem(addr,8,self.valA)
        elif self.icode==I_CALL:
            # call Dest：把返回地址 valP 压入新栈顶，供将来 ret 弹出使用
            self.write_mem(addr,8,self.valP)

        # 3. 读内存（教材 mem_read：仅 mrmovq/popq/ret 三条指令读内存）
        if self.icode in (I_MRMOVQ,I_POPQ,I_RET):
            # 读出的 8 字节暂存到 valM：mrmovq/popq 会在写回阶段写入目标寄存器，
            # ret 会在 update_pc 阶段作为返回地址赋给 PC
            self.valM=self.read_mem(addr,8)

    def write_back(self):
        """
        写回阶段 (Write Back)
        对应 SEQ 寄存器文件的两个写端口：端口 E 写 valE，端口 M 写 valM。
        本阶段决定"哪些寄存器被修改、写入什么值"。

        dstE（valE 的目的寄存器，教材 dstE 逻辑）：
          - rrmovq 是无条件传送：dstE = rB；
            cmovXX 与 rrmovq 共用 icode=2，靠 ifun 区分——
            只有当执行阶段算出的 Cnd 为真时才写回，否则 dstE=RNONE（相当于本次不写）。
            这就是"条件传送"：不发生控制流跳转，只是有条件地写寄存器；
          - irmovq/OPq：结果写入 rB（注意 irmovq 的目标是 rB，其 rA 字段固定为 F）；
          - pushq/popq/call/ret：valE 是执行阶段算出的"新 %rsp"，写回 %rsp，
            完成栈指针的更新。

        dstM（valM 的目的寄存器，教材 dstM 逻辑）：
          只有 mrmovq 和 popq 从内存读数据，读出的 valM 写入 rA。

        popq %rsp 的歧义与解决：
          popq %rsp 既要写 %rsp <- %rsp+8（dstE），又要写 %rsp <- 栈顶值（dstM），
          两个写端口指向同一寄存器，最终谁生效？
          Y86-64 的规定（CS:APP 异常栈语义）：以内存读出的 valM 为准。
          实现上只要"先写 dstE、后写 dstM"，后写的 valM 就会覆盖先写的 valE，
          从而自然满足这一语义，无需额外特判。

        RNONE 的保护：
          dst 为 RNONE(0xF) 表示"本指令不写这个端口"，直接跳过，
          保证 nop、jXX、call（只写 %rsp）等不会误改寄存器。
        """
        dstE=RNONE
        dstM=RNONE

        # 1. 确定 valE 的目标寄存器（教材 dstE 选择逻辑）
        if self.icode==I_RRMOVQ:
            # rrmovq 与 cmovXX 同族：ifun=0 时 check_cond 恒真（无条件传送）；
            # ifun!=0 时只有条件成立（Cnd）才写回 rB，否则不写（dstE=RNONE）
            dstE=self.rB if self.Cnd else RNONE
        elif self.icode in (I_IRMOVQ,I_ALU):
            # irmovq 的立即数（经 valE 透传）、OPq 的运算结果都写入 rB
            dstE=self.rB
        elif self.icode in (I_PUSHQ,I_POPQ,I_CALL,I_RET):
            # 四条栈操作指令：把新栈指针（%rsp±8，存于 valE）写回 %rsp
            dstE=RSP

        # 2. 确定 valM 的目标寄存器（教材 dstM 选择逻辑）
        # 只有 mrmovq（内存->寄存器）和 popq（栈顶->寄存器）产生内存读出数据
        if self.icode in (I_MRMOVQ,I_POPQ):
            dstM=self.rA

        # 3. 执行写回：先写 E 端口（valE），再写 M 端口（valM）。
        # 这个顺序就是 popq %rsp 语义的实现：若两个端口都是 %rsp，
        # 后写入的 valM（栈顶弹出的值）覆盖先写入的 valE（%rsp+8），
        # 最终 %rsp 得到的是内存里的值——与教材规定一致。
        # uint64 截断保证寄存器中永远存 64 位无符号表示（模拟 64 位硬件寄存器）。
        if dstE!=RNONE:
            self.REG[dstE]=self.uint64(self.valE)
        if dstM!=RNONE:
            self.REG[dstM]=self.uint64(self.valM)

    def update_pc(self):
        """
        更新 PC 阶段 (Update PC)
        对应 SEQ 的"Select PC"逻辑：决定下一个时钟周期从哪条指令开始取指。

        为什么需要一个独立的 PC 选择逻辑？
        因为 Y86-64 有三种"下一条指令地址"的来源，必须按指令类型选择：
          1. valP（顺序流）：绝大多数指令直接顺序执行，PC <- valP；
          2. valC（跳转/调用目标）：call 无条件跳到目标；jXX 看执行阶段算出的 Cnd，
             条件成立跳 valC，不成立则"落空"顺序执行 valP——这就是条件跳转的实现；
          3. valM（内存读出）：ret 的返回地址存在栈里，是访存阶段刚从栈顶弹出的 valM，
             所以 ret 必须等 memory_stage 之后才能确定 PC。

        与教材 SEQ 的对应关系（new_pc 的 HCL）：
          new_pc = icode==CALL ? valC
                 : icode==JMP && Cnd ? valC
                 : icode==RET ? valM
                 : valP
        本函数就是这个表达式的逐条实现。

        易错点说明：
          - jXX 条件不成立时 PC 必须取 valP（继续顺序执行），不能保持不变，
            否则会死循环在原地；
          - call 是无条件的，不看 Cnd；只有 jXX 看 Cnd；
          - 本阶段不改任何寄存器/内存/CC，只改 PC，属于纯控制逻辑。
        """
        if self.icode==I_CALL:
            # call Dest：无条件把 PC 设为调用目标 valC；
            # 返回地址 valP 已在访存阶段压栈，ret 时会弹回来
            self.PC=self.valC
        elif self.icode==I_JMP:
            # jXX Dest：执行阶段已根据 ifun 和 CC 算出 Cnd；
            # 条件成立 -> 跳到 valC；不成立 -> 顺序执行 valP
            self.PC=self.valC if self.Cnd else self.valP
        elif self.icode==I_RET:
            # ret：返回地址是访存阶段从栈顶弹出的 valM
            self.PC=self.valM
        else:
            # 其余所有指令（含 nop、传送、OPq、访存、栈操作）：顺序执行下一条
            self.PC=self.valP

    # ---------------- JSON 序列化输出 ----------------
    def dump_state(self):
        """将当前状态转存为字典"""
        mem_dump={}
        for addr in range(0,self.mem_size,8):
            val=struct.unpack('<q',self.memory[addr:addr+8])[0]
            if val!=0:
                mem_dump[str(addr)]=val

        state={
            "CC":dict(self.CC),
            "MEM":mem_dump,
            "PC":self.PC,
            "REG":{self.REG_NAMES[k]:self.to_signed64(v) for k,v in sorted(self.REG.items()) if k!=RNONE},
            "STAT":self.STAT
        }
        self.trace.append(state)

    # ---------------- 入口流转 ----------------
    def load_program(self,file_obj):
        """解析器 Parser"""
        for line in file_obj:
            idx=line.find('|')
            code_part=line[:idx].strip() if idx!=-1 else line.strip()
            if not code_part:continue
            if ':' in code_part:
                addr_str,data_str=code_part.split(':',1)
                addr_str,data_str=addr_str.strip(),data_str.strip()
                if addr_str and data_str:
                    addr=int(addr_str,16)
                    data_bytes=bytes.fromhex(data_str)
                    for i,b in enumerate(data_bytes):
                        if addr+i<len(self.memory):
                            self.memory[addr+i]=b

    def run(self):
        """主循环：时钟步进"""
        while self.STAT==AOK:
            self.fetch()
            if self.STAT!=AOK:
                self.dump_state()
                break

            self.decode()
            self.execute()
            self.memory_stage()

            self.write_back()

            if self.STAT!=AOK:
                self.dump_state()
                break

            self.update_pc()
            self.dump_state()

        print(json.dumps(self.trace,indent=4))

if __name__=="__main__":
    sim=Y86Simulator()
    sim.load_program(sys.stdin)
    sim.run()