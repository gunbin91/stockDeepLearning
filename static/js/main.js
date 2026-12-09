// AI 주식 분석 시스템 - 메인 JavaScript

$(document).ready(function() {
    // 전역 변수
    let socket = null;
    let currentAnalysis = null;
    let currentBacktest = null;
    
    // 초기화
    initializeApp();
    
    function initializeApp() {
        // 플래그 초기화
        window.analysisRunning = false;
        window.backtestRunning = false;
        
        // WebSocket 연결
        connectWebSocket();
        
        // 공통 이벤트 리스너 설정
        setupCommonEventListeners();
        
        // 페이지별 초기화
        initializePageSpecific();
        
        // 서버 상태 동기화
        syncServerStatus();
    }
    
    function connectWebSocket() {
        socket = io({
            timeout: 20000,        // 연결 타임아웃 20초
            pingTimeout: 60000,    // 핑 타임아웃 60초
            pingInterval: 25000    // 핑 간격 25초
        });
        
        socket.on('connect', function() {
            console.log('WebSocket 연결됨');
            // 탭/페이지 이동마다 뜨지 않도록: 세션당 1회만 표시
            try {
                if (!sessionStorage.getItem('wsConnectedToastShown')) {
                    sessionStorage.setItem('wsConnectedToastShown', '1');
                    showToast('서버에 연결되었습니다.', 'success');
                }
            } catch (e) {
                // storage 불가 시 토스트 생략 (반복 알림 방지)
            }
            // 연결 시 서버 상태 동기화
            syncServerStatus();
        });
        
        socket.on('disconnect', function() {
            console.log('WebSocket 연결 해제됨');
            // 재연결 시도 중이므로 토스트 표시하지 않음
        });
        
        socket.on('connect_error', function(error) {
            console.error('WebSocket 연결 오류:', error);
            showToast('서버 연결에 실패했습니다.', 'danger');
        });
    }
    
    function syncServerStatus() {
        // 서버 상태 확인
        checkServerStatus().then(function(serverRunning) {
            if (serverRunning !== window.analysisRunning) {
                console.log('서버-클라이언트 상태 불일치 감지, 동기화 중...');
                window.analysisRunning = serverRunning;
                updateAnalysisUI();
            }
        }).catch(function(error) {
            console.error('서버 상태 확인 실패:', error);
        });
    }
    
    function checkServerStatus() {
        return $.get('/api/analysis_status').then(function(data) {
            return data.analysis_running;
        }).catch(function() {
            return false; // 서버 오류 시 false로 가정
        });
    }
    
    function updateAnalysisUI() {
        if (window.analysisRunning) {
            $('#start_analysis_btn').prop('disabled', true).text('분석 실행 중...');
            $('#stop_analysis_btn_modal').show();
        } else {
            $('#start_analysis_btn').prop('disabled', false).html('<i class="fas fa-play me-1"></i>새로운 분석 시작');
            $('#stop_analysis_btn_modal').hide();
        }
    }
    
    function setupCommonEventListeners() {
        // 밝기 모드 토글 (light / soft-dark)
        function applyTheme(theme) {
            const next = (theme === 'light') ? 'light' : 'soft-dark';
            document.documentElement.setAttribute('data-theme', next);
            try { localStorage.setItem('uiTheme', next); } catch (e) {}
            const label = next === 'light' ? '라이트' : '소프트 다크';
            const icon = next === 'light' ? 'fa-sun' : 'fa-moon';
            $('#themeToggleLabel').text(label);
            $('#themeToggleBtn').find('i').attr('class', `fas ${icon} me-1`);
        }

        const savedTheme = (function() {
            try { return localStorage.getItem('uiTheme'); } catch (e) { return null; }
        })();
        applyTheme(savedTheme || document.documentElement.getAttribute('data-theme') || 'soft-dark');

        $('#themeToggleBtn').on('click', function() {
            const current = document.documentElement.getAttribute('data-theme') || 'soft-dark';
            applyTheme(current === 'light' ? 'soft-dark' : 'light');
        });

        // 레이아웃 너비 토글 (기본 / 넓게) — 페이지 셸 max-width 확장
        function applyLayoutWidth(wide) {
            const isWide = !!wide;
            document.documentElement.setAttribute('data-layout', isWide ? 'wide' : 'default');
            try { localStorage.setItem('uiLayoutWide', isWide ? '1' : '0'); } catch (e) {}
            $('#layoutWidthToggleLabel').text(isWide ? '기본 폭' : '넓게');
            $('#layoutWidthToggleBtn').find('i').attr(
                'class',
                isWide ? 'fas fa-compress-alt me-1' : 'fas fa-expand-alt me-1'
            );
            $('#layoutWidthToggleBtn').toggleClass('is-active', isWide);
            // DataTables 폭 재계산 (있을 때만)
            try {
                if ($.fn.DataTable) {
                    $.fn.dataTable.tables({ visible: true, api: true }).columns.adjust();
                }
            } catch (e) {}
        }

        const savedWide = (function() {
            try { return localStorage.getItem('uiLayoutWide') === '1'; } catch (e) { return false; }
        })();
        applyLayoutWidth(savedWide || document.documentElement.getAttribute('data-layout') === 'wide');

        $('#layoutWidthToggleBtn').on('click', function() {
            const nowWide = document.documentElement.getAttribute('data-layout') === 'wide';
            applyLayoutWidth(!nowWide);
        });
        
        // 토스트 알림 자동 숨김
        $('.toast').on('hidden.bs.toast', function() {
            $(this).remove();
        });
        
        // 폼 유효성 검사
        $('form').on('submit', function(e) {
            if (!validateForm($(this))) {
                e.preventDefault();
                return false;
            }
        });
        
        // 숫자 입력 필드 포맷팅
        $('input[type="number"]').on('blur', function() {
            formatNumberInput($(this));
        });

        // 가중치 수정 버튼 (주식추천/백테스트 공용)
        $(document).on('click', '.btn-edit-weights', function() {
            openWeightsModal();
        });
    }
    
    function initializePageSpecific() {
        const currentPage = window.location.pathname;
        
        switch(currentPage) {
            case '/':
                initializeIndexPage();
                break;
            case '/model_analysis':
                initializeModelAnalysisPage();
                break;
            case '/backtest':
                initializeBacktestPage();
                break;
        }
    }
    
    function initializeIndexPage() {
        // 주식 테이블 초기화
        if ($('#stock_table').length) {
            initializeStockTable();
        }
        
        // 분석 관련 이벤트
        setupAnalysisEvents();
    }
    
    function initializeModelAnalysisPage() {
        // 피처 중요도 차트 초기화
        if ($('#feature_importance_chart').length) {
            initializeFeatureChart();
        }
        
        // 피처 테이블 초기화
        if ($('#feature_table').length) {
            initializeFeatureTable();
        }
    }
    
    function initializeBacktestPage() {
        // 백테스팅 관련 이벤트
        setupBacktestEvents();
        
        // 기존 리포트 로드
        if ($('#backtest_report').length) {
            loadBacktestReport();
        }
    }
    
    function initializeStockTable() {
        // DataTables 재초기화 방지
        if (!$.fn.DataTable.isDataTable('#stock_table')) {
            $('#stock_table').DataTable({
                pageLength: 25,
                order: [[0, 'asc']],
                autoWidth: false,
                scrollX: true,
                scrollCollapse: false,
                fixedColumns: false,
                language: {
                    "lengthMenu": "페이지당 _MENU_ 개씩 보기",
                    "zeroRecords": "데이터가 없습니다",
                    "info": "_START_ - _END_ / _TOTAL_ 개",
                    "infoEmpty": "0 개",
                    "infoFiltered": "(전체 _MAX_ 개 중 필터링됨)",
                    "search": "검색:",
                    "paginate": {
                        "first": "처음",
                        "last": "마지막",
                        "next": "다음",
                        "previous": "이전"
                    }
                },
                columnDefs: [
                    { targets: [0], width: '70px', className: 'text-center' },      // 최종순위
                    { targets: [1], width: '120px', className: 'text-start' },     // 종목명
                    { targets: [2], width: '80px', className: 'text-start' },     // 종목코드
                    { targets: [3], width: '100px', className: 'text-start' },  // 현재가
                    { targets: [4], width: '80px', className: 'text-start' },  // 등락율
                    { targets: [5], width: '100px', className: 'text-start' },      // 기준일가
                    { targets: [6], width: '90px', className: 'text-start' }, // 최종점수
                    { targets: [7], width: '100px', className: 'text-start' }, // RF상승확률
                    { targets: [8], width: '110px', className: 'text-start' }, // LGBM상승확률
                    { targets: [9], width: '120px', className: 'text-start' }, // CatBoost상승확률
                    { targets: [10], width: '100px', className: 'text-start' }       // 시가총액
                ],
                responsive: false,
                drawCallback: function() {
                    // 테이블이 다시 그려질 때마다 색상 적용
                    applyChangeRateColors();
                    applyPriceColors();
                }
            });
        }
    }
    
    function applyChangeRateColors() {
        $('.change-cell').each(function() {
            const changeText = $(this).text();
            if (changeText.includes('+')) {
                $(this).addClass('text-danger fw-bold');
            } else if (changeText.includes('-')) {
                $(this).addClass('text-primary fw-bold');
            }
        });
    }
    
    function applyPriceColors() {
        $('.price-cell').each(function() {
            const row = $(this).closest('tr');
            const currentPrice = parseFloat($(this).text().replace(/,/g, ''));
            const basePrice = parseFloat(row.find('td:eq(5)').text().replace(/,/g, ''));
            
            if (currentPrice > basePrice) {
                $(this).addClass('text-danger fw-bold'); // 상승: 빨간색
            } else if (currentPrice < basePrice) {
                $(this).addClass('text-primary fw-bold'); // 하락: 파란색
            }
        });
    }
    
    function setupAnalysisEvents() {
        // 분석 시작 버튼
        $('#start_analysis_btn').on('click', function() {
            startAnalysis();
        });
        
        
        // 분석 실행 버튼 (모달 내부)
        $('#execute_analysis_btn').on('click', function() {
            executeAnalysis();
        });
        
        // 분석 중단 버튼 (팝업 내부)
        $('#stop_analysis_btn_modal').on('click', function() {
            stopAnalysis();
        });
        
        // 모달이 열릴 때 서버 상태 확인
        $('#analysis_modal').on('show.bs.modal', function() {
            checkServerStatus().then(function(serverRunning) {
                if (serverRunning) {
                    // 서버에서 분석이 실행 중이면 실행 중 상태로 표시
                    showAnalysisRunningState();
                    window.analysisRunning = true;
                    $('#start_analysis_btn').prop('disabled', true).text('분석 실행 중...');
                } else {
                    // 서버에서 분석이 실행 중이 아니면 준비 상태로 표시
                    showAnalysisReadyState();
                    window.analysisRunning = false;
                    $('#start_analysis_btn').prop('disabled', false).html('<i class="fas fa-play me-1"></i>새로운 분석 시작');
                }
            }).catch(function(error) {
                console.error('서버 상태 확인 실패:', error);
                // 서버 상태 확인 실패 시 준비 상태로 표시
                showAnalysisReadyState();
            });
        });
        
        // 팝업이 닫힐 때 분석 종료 (서버 상태 확인 후)
        $('#analysis_modal').on('hidden.bs.modal', function() {
            if (window.analysisRunning) {
                // 서버 상태 확인 후 처리
                checkServerStatus().then(function(serverRunning) {
                    if (serverRunning && window.analysisRunning) {
                        // 서버와 클라이언트 모두 실행 중이면 중지 요청
                        stopAnalysis();
                    } else {
                        // 상태 불일치 시 클라이언트 상태만 초기화
                        resetAnalysisState();
                    }
                }).catch(function(error) {
                    console.error('서버 상태 확인 실패:', error);
                    // 서버 상태 확인 실패 시 안전하게 중지
                    stopAnalysis();
                });
            }
        });
        
        // 주식 행 클릭 (이벤트 위임으로 동적 생성된 행에도 적용)
        $(document).on('click', '.stock-row', function() {
            const ticker = $(this).data('ticker');
            const name = $(this).data('name');
            showStockDetails(ticker, name);
        });
        
        // 분석 로그 수신
        if (socket) {
            socket.on('analysis_log', function(data) {
                updateAnalysisLog(data.message);
            });
            
            socket.on('analysis_complete', function(data) {
                handleAnalysisComplete(data);
            });
        }
    }
    
    function startAnalysis() {
        // 메인 페이지의 분석 기준일을 모달로 복사
        const analysisDate = $('#analysis_date').val();
        $('#modal_analysis_date').val(analysisDate);
        
        // 모달 상태 초기화
        showAnalysisReadyState();
        
        // 모달 표시
        $('#analysis_modal').modal('show');
    }
    
    function resetAnalysisState() {
        // 분석 실행 중 플래그 해제
        window.analysisRunning = false;
        
        // 분석 시작 버튼 다시 활성화
        $('#start_analysis_btn').prop('disabled', false).html('<i class="fas fa-play me-1"></i>새로운 분석 시작');
        
        // 모달 상태를 준비 상태로 변경
        showAnalysisReadyState();
    }
    
    function showAnalysisReadyState() {
        // 분석 준비 상태 표시
        $('#analysis_ready_section').show();
        $('#analysis_running_section').hide();
        
        // 분석 실행 버튼 활성화
        $('#execute_analysis_btn').prop('disabled', false).html('<i class="fas fa-play me-1"></i>분석 실행');
    }
    
    function showAnalysisRunningState() {
        // 분석 실행 중 상태 표시
        $('#analysis_ready_section').hide();
        $('#analysis_running_section').show();
        
        // 로그 초기화
        $('#analysis_log').text('');
        $('#total_logs').text('0');
        $('#displayed_logs').text('0');
        $('#analysis_status').html('🔄 진행 중');
    }
    
    function executeAnalysis() {
        const analysisDate = $('#modal_analysis_date').val();
        if (!analysisDate) {
            showToast('분석 기준일을 선택해주세요.', 'warning');
            return;
        }
        
        // 서버 상태 확인 후 진행
        checkServerStatus().then(function(serverRunning) {
            if (serverRunning || window.analysisRunning) {
                showToast('이미 분석이 실행 중입니다.', 'warning');
                return;
            }
            
            // 분석 실행 중 상태로 변경
            showAnalysisRunningState();
            
            // 즉시 플래그 설정 및 버튼 비활성화 (중복 실행 방지)
            window.analysisRunning = true;
            $('#start_analysis_btn').prop('disabled', true).text('분석 실행 중...');
            
            // 분석 시작 요청
            $.ajax({
                url: '/api/start_analysis',
                method: 'POST',
                contentType: 'application/json',
                data: JSON.stringify({analysis_date: analysisDate}),
                success: function(response) {
                    console.log('분석 시작:', response);
                    showToast('분석이 시작되었습니다.', 'info');
                },
                error: function(xhr) {
                    // 오류 발생 시 상태 복구
                    resetAnalysisState();
                    
                    const error = JSON.parse(xhr.responseText);
                    showToast('분석 시작 중 오류: ' + error.error, 'danger');
                    $('#analysis_modal').modal('hide');
                }
            });
        }).catch(function(error) {
            console.error('서버 상태 확인 실패:', error);
            showToast('서버 상태를 확인할 수 없습니다.', 'warning');
        });
    }
    
    
    function stopAnalysis() {
        if (confirm('실행 중인 분석을 중단하시겠습니까?')) {
            $.ajax({
                url: '/api/stop_analysis',
                method: 'POST',
                success: function(response) {
                    showToast('분석이 중단되었습니다.', 'warning');
                    // 상태 복구
                    resetAnalysisState();
                    $('#analysis_modal').modal('hide');
                },
                error: function(xhr) {
                    const error = JSON.parse(xhr.responseText);
                    showToast('분석 중단 중 오류: ' + error.error, 'danger');
                }
            });
        }
    }
    
    function showStockDetails(ticker, name) {
        // 종목코드를 문자열로 변환하고 6자리로 패딩 (호환성 개선)
        const tickerStr = String(ticker);
        const paddedTicker = tickerStr.length < 6 ? ('000000' + tickerStr).slice(-6) : tickerStr;
        
        // 차트 섹션 표시
        $('#chart_title').text(`📈 [${name}] 상세 차트`);
        $('#chart_section').show();
        
        // 피처 섹션 표시
        $('#features_title').text(`📊 ${name} (${ticker}) 분석 피처 데이터`);
        $('#features_section').show();
        
        // 차트 로딩
        $('#stock_chart').html('<div class="text-center"><i class="fas fa-spinner fa-spin fa-2x"></i><br>차트를 불러오는 중...</div>');
        
        // 차트 데이터 요청
        $.get(`/api/stock_chart/${paddedTicker}?name=${encodeURIComponent(name)}`)
            .done(function(data) {
                if (data.chart) {
                    try {
                        const chartData = JSON.parse(data.chart);
                        // 기존 차트 제거 후 새로 생성
                        $('#stock_chart').empty();
                        Plotly.newPlot('stock_chart', chartData.data, chartData.layout, {
                            responsive: true,
                            displayModeBar: true,
                            modeBarButtonsToRemove: ['pan2d', 'lasso2d', 'select2d']
                        });
                        console.log('차트 렌더링 완료:', paddedTicker);
                    } catch (error) {
                        console.error('차트 렌더링 오류:', error);
                        $('#stock_chart').html('<div class="alert alert-warning">차트 데이터 형식 오류</div>');
                    }
                } else {
                    $('#stock_chart').html('<div class="alert alert-warning">차트를 표시할 수 없습니다.</div>');
                }
            })
            .fail(function(xhr, status, error) {
                console.error('차트 로드 실패:', error);
                $('#stock_chart').html('<div class="alert alert-danger">차트 로드 중 오류가 발생했습니다.</div>');
            });
        
        // 피처 데이터 요청
        $.get(`/api/stock_features/${paddedTicker}`)
            .done(function(data) {
                if (data.features) {
                    const tbody = $('#features_tbody');
                    tbody.empty();
                    for (const [feature, value] of Object.entries(data.features)) {
                        // JSON 문자열인지 확인하고 적절히 표시
                        let displayValue = value;
                        try {
                            const parsed = JSON.parse(value);
                            if (Array.isArray(parsed)) {
                                displayValue = parsed.join(', ');
                            } else if (typeof parsed === 'object') {
                                displayValue = JSON.stringify(parsed, null, 2);
                            }
                        } catch (e) {
                            // JSON이 아닌 경우 그대로 표시
                            displayValue = value;
                        }
                        tbody.append(`<tr><td>${feature}</td><td>${displayValue}</td></tr>`);
                    }
                } else {
                    $('#features_tbody').html('<tr><td colspan="2" class="text-center">피처 데이터를 찾을 수 없습니다.</td></tr>');
                }
            })
            .fail(function() {
                $('#features_tbody').html('<tr><td colspan="2" class="text-center text-danger">피처 데이터 로드 중 오류가 발생했습니다.</td></tr>');
            });
    }
    
    function updateAnalysisLog(message) {
        const logContainer = $('#analysis_log');
        
        if (logContainer.length === 0) {
            return;
        }
        
        // 진행률 패턴 감지 (터미널 스타일 처리)
        const progressPattern = /^\[PROGRESS\]/;
        const isProgressMessage = progressPattern.test(message);
        
        // 진행률 메시지가 아닌 경우에만 중복 필터링 적용
        if (!isProgressMessage) {
            // 중복 메시지 필터링 (마지막 3줄과 비교)
            const currentLog = logContainer.text();
            const lines = currentLog.split('\n').filter(line => line.trim());
            const lastThreeLines = lines.slice(-3);
            
            // 동일한 메시지가 최근 3줄에 있으면 무시
            if (lastThreeLines.includes(message)) {
                return;
            }
        }
        
        const currentLog = logContainer.text();
        
        if (isProgressMessage) {
            // 진행률 메시지는 같은 줄에서 업데이트 (터미널 스타일)
            const currentLogLines = currentLog.split('\n').filter(line => line.trim() !== '');
            const lastLine = currentLogLines.length > 0 ? currentLogLines[currentLogLines.length - 1] : '';
            const isLastLineProgress = lastLine.startsWith('[PROGRESS]');
            
            // 마지막 줄이 진행률이면 덮어쓰기, 아니면 새 줄 추가
            if (currentLogLines.length > 0 && isLastLineProgress) {
                // 덮어쓰기: 마지막 진행률 메시지를 새 메시지로 교체
                currentLogLines[currentLogLines.length - 1] = message;
                logContainer.text(currentLogLines.join('\n'));
            } else {
                // 새 줄에 추가
                logContainer.text(currentLog + message + '\n');
            }
        } else {
            // 일반 로그는 새 줄에 추가
            logContainer.text(currentLog + message + '\n');
        }
        
        logContainer.scrollTop(logContainer[0].scrollHeight);
        
        // 로그 통계 업데이트
        const finalLines = logContainer.text().split('\n').filter(line => line.trim());
        $('#total_logs').text(finalLines.length);
        $('#displayed_logs').text(finalLines.length);
    }
    
    function handleAnalysisComplete(data) {
        if (data.success) {
            $('#analysis_status').html('<span class="text-success">✅ 완료</span>');
            showToast('분석이 완료되었습니다.', 'success');
            setTimeout(function() {
                $('#analysis_modal').modal('hide');
                location.reload();
            }, 2000);
        } else {
            $('#analysis_status').html('<span class="text-danger">❌ 오류</span>');
            showToast('분석 중 오류가 발생했습니다: ' + data.error, 'danger');
            setTimeout(function() {
                $('#analysis_modal').modal('hide');
                // 오류 발생 시 상태 복구
                resetAnalysisState();
            }, 3000);
        }
        // 분석 완료 시 서버 상태 동기화
        syncServerStatus();
    }
    
    function setupBacktestEvents() {
        // 백테스팅 실행 버튼 (모달 내부)
        $('#execute_backtest_btn').on('click', function() {
            executeBacktest();
        });
        
        // 백테스팅 중단 버튼 (모달 내부)
        $('#stop_backtest_btn_modal').on('click', function() {
            stopBacktest();
        });
        
        // 캐시 파일 삭제 버튼
        $('#delete_cache_btn').on('click', function() {
            deleteBacktestCache();
        });
        
        // 가중치 최적화 버튼
        $('#optimize_weights_btn').on('click', function() {
            startWeightOptimization();
        });
        
        // 모달이 열릴 때 서버 상태 확인 및 날짜 기본값 설정
        $('#backtest_modal').on('show.bs.modal', function() {
            // 날짜 필드 기본값 설정 (시작일: 1년 전, 종료일: 오늘)
            const today = new Date();
            const oneYearAgo = new Date(today);
            oneYearAgo.setFullYear(today.getFullYear() - 1);
            
            // 날짜를 YYYY-MM-DD 형식으로 변환
            const formatDate = function(date) {
                const year = date.getFullYear();
                const month = String(date.getMonth() + 1).padStart(2, '0');
                const day = String(date.getDate()).padStart(2, '0');
                return `${year}-${month}-${day}`;
            };
            
            // 날짜 필드가 비어있을 때만 기본값 설정
            if (!$('#modal_start_date').val()) {
                $('#modal_start_date').val(formatDate(oneYearAgo));
            }
            if (!$('#modal_end_date').val()) {
                $('#modal_end_date').val(formatDate(today));
            }
            
            checkBacktestServerStatus().then(function(serverRunning) {
                if (serverRunning) {
                    // 서버에서 백테스팅이 실행 중이면 실행 중 상태로 표시
                    showBacktestRunningState();
                    window.backtestRunning = true;
                } else {
                    // 서버에서 백테스팅이 실행 중이 아니면 준비 상태로 표시
                    showBacktestReadyState();
                    window.backtestRunning = false;
                }
            }).catch(function(error) {
                console.error('서버 상태 확인 실패:', error);
                // 서버 상태 확인 실패 시 준비 상태로 표시
                showBacktestReadyState();
            });
        });
        
        // 모달이 닫힐 때 백테스팅 종료 (서버 상태 확인 후)
        $('#backtest_modal').on('hidden.bs.modal', function() {
            if (window.backtestRunning) {
                // 서버 상태 확인 후 처리
                checkBacktestServerStatus().then(function(serverRunning) {
                    if (serverRunning && window.backtestRunning) {
                        // 서버와 클라이언트 모두 실행 중이면 중지 요청
                        stopBacktest();
                    } else {
                        // 상태 불일치 시 클라이언트 상태만 초기화
                        resetBacktestState();
                    }
                }).catch(function(error) {
                    console.error('서버 상태 확인 실패:', error);
                    // 서버 상태 확인 실패 시 안전하게 중지
                    stopBacktest();
                });
            }
        });
        
        // 백테스팅 로그 수신
        if (socket) {
            socket.on('backtest_log', function(data) {
                updateBacktestLog(data.message);
            });
            
            socket.on('backtest_complete', function(data) {
                handleBacktestComplete(data);
            });
        }
    }
    
    function executeBacktest() {
        // 날짜 입력값 가져오기
        const startDate = $('#modal_start_date').val();
        const endDate = $('#modal_end_date').val();
        
        // 날짜 유효성 검증
        if (!startDate || !endDate) {
            showToast('시작일과 종료일을 모두 입력해주세요.', 'warning');
            return;
        }
        
        const startDateObj = new Date(startDate);
        const endDateObj = new Date(endDate);
        const today = new Date();
        today.setHours(0, 0, 0, 0);
        endDateObj.setHours(0, 0, 0, 0);  // 시간 정보 제거하여 날짜만 비교
        
        // 종료일이 오늘보다 미래인지 확인 (오늘까지는 선택 가능)
        if (endDateObj > today) {
            showToast('종료일은 오늘 날짜를 초과할 수 없습니다.', 'warning');
            return;
        }
        
        // 시작일이 종료일보다 이후인지 확인
        if (startDateObj >= endDateObj) {
            showToast('시작일은 종료일보다 이전이어야 합니다.', 'warning');
            return;
        }
        
        const rankFrom = parseInt($('#modal_rank_from').val(), 10);
        const rankTo = parseInt($('#modal_rank_to').val(), 10);
        if (!rankFrom || !rankTo || rankFrom < 1 || rankTo < rankFrom) {
            showToast('매수 끝 순위는 시작 순위 이상이어야 합니다.', 'warning');
            return;
        }
        const marcapMinRaw = $('#modal_marcap_min').val();
        const marcapMaxRaw = $('#modal_marcap_max').val();
        const marcapMin = marcapMinRaw === '' ? 0 : parseFloat(marcapMinRaw);
        const marcapMax = marcapMaxRaw === '' ? null : parseFloat(marcapMaxRaw);
        if (Number.isNaN(marcapMin) || marcapMin < 0) {
            showToast('시가총액 최소값은 0 이상이어야 합니다.', 'warning');
            return;
        }
        if (marcapMax !== null && (Number.isNaN(marcapMax) || marcapMax < 0)) {
            showToast('시가총액 최대값이 올바르지 않습니다.', 'warning');
            return;
        }
        if (marcapMax !== null && marcapMax > 0 && marcapMin > 0 && marcapMax < marcapMin) {
            showToast('시가총액 최대값은 최소값 이상이어야 합니다.', 'warning');
            return;
        }

        // 폼 데이터 수집
        const formData = {
            capital: parseInt($('#modal_capital').val()),
            max_hold: parseInt($('#modal_max_hold').val()),
            take_profit: parseFloat($('#modal_take_profit').val()),
            stop_loss: parseFloat($('#modal_stop_loss').val()),
            top_n: parseInt($('#modal_top_n').val()),
            rank_from: rankFrom,
            rank_to: rankTo,
            marcap_min: marcapMin,
            marcap_max: (marcapMax !== null && marcapMax > 0) ? marcapMax : null,
            transaction_fee: parseFloat($('#modal_transaction_fee').val()),
            start_date: startDate,
            end_date: endDate,
            use_cache: $('#use_cache_checkbox').is(':checked'),
            exclude_bb_gt_1_2: $('#exclude_bb_gt_12_checkbox').is(':checked'),
            exclude_rf_lgbm_gap_gt_0_22: $('#exclude_rf_lgbm_gap_checkbox').is(':checked'),
            exclude_atr_ge_11: $('#exclude_atr_ge_11_checkbox').is(':checked'),
            exclude_kospi_disp_lt_100: $('#exclude_kospi_disp_lt_100_checkbox').is(':checked')
        };
        
        // 서버 상태 확인 후 진행
        checkBacktestServerStatus().then(function(serverRunning) {
            if (serverRunning || window.backtestRunning) {
                showToast('이미 백테스팅이 실행 중입니다.', 'warning');
                return;
            }
            
            // 백테스팅 실행 중 상태로 변경
            showBacktestRunningState();
            
            // 즉시 플래그 설정 (중복 실행 방지)
            window.backtestRunning = true;
            
            // 백테스팅 시작 요청
            $.ajax({
                url: '/api/start_backtest',
                method: 'POST',
                contentType: 'application/json',
                data: JSON.stringify(formData),
                success: function(response) {
                    console.log('백테스팅 시작:', response);
                    showToast('백테스팅이 시작되었습니다.', 'info');
                },
                error: function(xhr) {
                    // 오류 발생 시 상태 복구
                    resetBacktestState();
                    
                    const error = JSON.parse(xhr.responseText);
                    showToast('백테스팅 시작 중 오류: ' + error.error, 'danger');
                }
            });
        }).catch(function(error) {
            console.error('서버 상태 확인 실패:', error);
            showToast('서버 상태를 확인할 수 없습니다.', 'warning');
        });
    }
    
    function updateBacktestLog(message) {
        const logContainer = $('#backtest_log');
        const isProgressMessage = message.startsWith('[PROGRESS]');
        
        const currentLog = logContainer.text();
        
        if (isProgressMessage) {
            // 진행률 메시지는 같은 줄에서 업데이트 (터미널 스타일)
            const currentLogLines = currentLog.split('\n').filter(line => line.trim() !== '');
            const lastLine = currentLogLines.length > 0 ? currentLogLines[currentLogLines.length - 1] : '';
            const isLastLineProgress = lastLine.startsWith('[PROGRESS]');
            
            // 마지막 줄이 진행률이면 덮어쓰기, 아니면 새 줄 추가
            if (currentLogLines.length > 0 && isLastLineProgress) {
                // 덮어쓰기: 마지막 진행률 메시지를 새 메시지로 교체
                currentLogLines[currentLogLines.length - 1] = message;
                logContainer.text(currentLogLines.join('\n'));
            } else {
                // 새 줄에 추가
                logContainer.text(currentLog + message + '\n');
            }
        } else {
            // 일반 로그는 새 줄에 추가
            logContainer.text(currentLog + message + '\n');
        }
        
        logContainer.scrollTop(logContainer[0].scrollHeight);
    }
    
    function checkBacktestServerStatus() {
        return $.get('/api/backtest_status').then(function(data) {
            return data.backtest_running;
        }).catch(function() {
            return false; // 서버 오류 시 false로 가정
        });
    }
    
    function showBacktestReadyState() {
        // 백테스팅 준비 상태 표시
        $('#backtest_ready_section').show();
        $('#backtest_running_section').hide();
        
        // 백테스팅 실행 버튼 활성화
        $('#execute_backtest_btn').prop('disabled', false).html('<i class="fas fa-play me-1"></i>백테스팅 실행');
    }
    
    function showBacktestRunningState() {
        // 백테스팅 실행 중 상태 표시
        $('#backtest_ready_section').hide();
        $('#backtest_running_section').show();
        
        // 로그 초기화
        $('#backtest_log').text('');
    }
    
    function stopBacktest() {
        if (confirm('실행 중인 백테스팅을 중단하시겠습니까?')) {
            $.ajax({
                url: '/api/stop_backtest',
                method: 'POST',
                success: function(response) {
                    showToast('백테스팅이 중단되었습니다.', 'warning');
                    // 상태 복구
                    resetBacktestState();
                },
                error: function(xhr) {
                    const error = JSON.parse(xhr.responseText);
                    showToast('백테스팅 중단 중 오류: ' + error.error, 'danger');
                }
            });
        }
    }
    
    function resetBacktestState() {
        // 백테스팅 실행 중 플래그 해제
        window.backtestRunning = false;
        
        // 모달 상태를 준비 상태로 변경
        showBacktestReadyState();
    }
    
    function deleteBacktestCache() {
        if (!confirm('백테스팅 캐시 파일을 삭제하시겠습니까?')) {
            return;
        }
        
        $.ajax({
            url: '/api/delete_backtest_cache',
            method: 'POST',
            contentType: 'application/json',
            data: JSON.stringify({}),
            success: function(response) {
                showToast('캐시 파일이 삭제되었습니다.', 'success');
            },
            error: function(xhr) {
                const error = JSON.parse(xhr.responseText);
                showToast('캐시 파일 삭제 중 오류: ' + error.error, 'danger');
            }
        });
    }
    
    function startWeightOptimization() {
        // 백테스팅이 실행 중이면 거부
        if (window.backtestRunning) {
            showToast('백테스팅이 실행 중입니다. 완료될 때까지 기다려주세요.', 'warning');
            return;
        }
        
        // 확인 메시지
        if (!confirm('가중치 최적화를 시작하시겠습니까?\n\n여러 가중치 조합을 테스트하므로 시간이 오래 걸릴 수 있습니다.')) {
            return;
        }
        
        // 백테스팅 파라미터 수집 (디폴트 값)
        const backtestParams = {
            capital: parseInt($('#modal_capital').val()) || 10000000,
            max_hold: parseInt($('#modal_max_hold').val()) || 9,
            take_profit: parseFloat($('#modal_take_profit').val()) || 10.0,
            stop_loss: parseFloat($('#modal_stop_loss').val()) || 30.0,
            top_n: parseInt($('#modal_top_n').val()) || 2,
            rank_from: parseInt($('#modal_rank_from').val(), 10) || 1,
            rank_to: parseInt($('#modal_rank_to').val(), 10) || 15,
            marcap_min: $('#modal_marcap_min').val() === '' ? 0 : (parseFloat($('#modal_marcap_min').val()) || 1000),
            marcap_max: ($('#modal_marcap_max').val() === '' || parseFloat($('#modal_marcap_max').val()) <= 0) ? null : parseFloat($('#modal_marcap_max').val()),
            transaction_fee: parseFloat($('#modal_transaction_fee').val()) || 0.015,
            start_date: $('#modal_start_date').val(),
            end_date: $('#modal_end_date').val(),
            use_cache: true,  // 캐시 사용 강제
            exclude_bb_gt_1_2: $('#exclude_bb_gt_12_checkbox').is(':checked'),
            exclude_rf_lgbm_gap_gt_0_22: $('#exclude_rf_lgbm_gap_checkbox').is(':checked'),
            exclude_atr_ge_11: $('#exclude_atr_ge_11_checkbox').is(':checked'),
            exclude_kospi_disp_lt_100: $('#exclude_kospi_disp_lt_100_checkbox').is(':checked')
        };
        
        // 진행 모달 표시
        $('#optimize_weights_modal').modal('show');
        $('#optimize_progress_bar').css('width', '0%').text('0%');
        $('#current_weights_display').text('초기화 중...');
        $('#optimize_status_text').text('가중치 조합 생성 중...');
        
        // WebSocket 이벤트 리스너 설정 (한 번만)
        if (socket && !window.optimizeListenersSetup) {
            window.optimizeListenersSetup = true;
            
            // 진행률 업데이트
            socket.on('optimize_progress', function(data) {
                const progress = data.progress || 0;
                const current = data.current || 0;
                const total = data.total || 0;
                const weights = data.current_weights || {};
                
                $('#optimize_progress_bar').css('width', progress + '%').text(progress + '%');
                $('#optimize_status_text').text(
                    `가중치 조합 테스트 중... (${current}/${total})`
                );
                
                if (weights && Object.keys(weights).length > 0) {
                    const mlWeight = (weights.ml_pred_proba || 0).toFixed(1);
                    const lgbmWeight = (weights.lgbm_pred_proba || 0).toFixed(1);
                    const catboostWeight = (weights.catboost_pred_proba || 0).toFixed(1);
                    $('#current_weights_display').text(
                        `ML: ${mlWeight}, LGBM: ${lgbmWeight}, CatBoost: ${catboostWeight}`
                    );
                }
            });
            
            // 최적화 완료
            socket.on('optimize_complete', function(response) {
                if (response.success) {
                    $('#optimize_weights_modal').modal('hide');
                    if (response.successful === 0 && response.error_message) {
                        // 모든 테스트 실패 시 에러 메시지 표시
                        const errorMsg = '가중치 최적화 실패\n\n' + response.error_message + '\n\n서버 로그를 확인해주세요.';
                        const errorHtml = `
                            <div class="modal fade" id="optimize_error_modal" tabindex="-1">
                                <div class="modal-dialog">
                                    <div class="modal-content">
                                        <div class="modal-header bg-danger text-white">
                                            <h5 class="modal-title">가중치 최적화 실패</h5>
                                            <button type="button" class="btn-close btn-close-white" data-bs-dismiss="modal"></button>
                                        </div>
                                        <div class="modal-body">
                                            <p class="text-danger">모든 가중치 조합 테스트가 실패했습니다.</p>
                                            <label class="form-label">에러 메시지 (복사 가능):</label>
                                            <textarea class="form-control" rows="10" readonly style="font-family: monospace; font-size: 0.875rem;">${errorMsg}</textarea>
                                        </div>
                                        <div class="modal-footer">
                                            <button type="button" class="btn btn-secondary" data-bs-dismiss="modal">닫기</button>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        `;
                        $('body').append(errorHtml);
                        $('#optimize_error_modal').modal('show');
                        $('#optimize_error_modal').on('hidden.bs.modal', function() {
                            $(this).remove();
                        });
                        return;
                    }
                    showOptimizationResults(response);
                } else {
                    showToast('가중치 최적화 실패: ' + (response.error || '알 수 없는 오류'), 'danger');
                    $('#optimize_weights_modal').modal('hide');
                }
            });
        }
        
        // 최적화 시작 (비동기)
        $.ajax({
            url: '/api/optimize_weights',
            method: 'POST',
            contentType: 'application/json',
            data: JSON.stringify(backtestParams),
            timeout: 10000,  // 시작 요청만 10초 타임아웃
            success: function(response) {
                // 시작 성공, 진행률은 WebSocket으로 받음
                showToast('가중치 최적화가 시작되었습니다.', 'info');
            },
            error: function(xhr) {
                let errorMsg = '알 수 없는 오류';
                try {
                    const error = JSON.parse(xhr.responseText);
                    errorMsg = error.error || errorMsg;
                } catch (e) {
                    errorMsg = xhr.statusText || errorMsg;
                }
                showToast('가중치 최적화 시작 실패: ' + errorMsg, 'danger');
                $('#optimize_weights_modal').modal('hide');
            }
        });
    }
    
    function showOptimizationResults(response) {
        const results = response.results || [];
        const totalTested = response.total_tested || 0;
        const successful = response.successful || 0;
        
        // 요약 텍스트 업데이트
        $('#optimize_summary_text').text(
            `총 ${totalTested}개 조합 중 ${successful}개 성공, Top 20 결과 표시`
        );
        
        // 결과 테이블 생성
        const tbody = $('#optimize_results_table');
        tbody.empty();
        
        if (results.length === 0) {
            tbody.append('<tr><td colspan="10" class="text-center">결과가 없습니다.</td></tr>');
        } else {
            results.forEach(function(result, index) {
                const weights = result.weights || {};
                const mlWeight = (weights.ml_pred_proba || 0).toFixed(1);
                const lgbmWeight = (weights.lgbm_pred_proba || 0).toFixed(1);
                const catboostWeight = (weights.catboost_pred_proba || 0).toFixed(1);
                const totalReturn = ((result.total_return || 0) * 100).toFixed(2);
                const winRate = ((result.win_rate || 0) * 100).toFixed(2);
                const annualReturn = ((result.annual_return || 0) * 100).toFixed(2);
                const sharpeRatio = (result.sharpe_ratio || 0).toFixed(3);
                const mdd = ((result.mdd || 0) * 100).toFixed(2);
                
                const row = $('<tr>');
                row.append($('<td>').text(index + 1));
                row.append($('<td>').text(mlWeight));
                row.append($('<td>').text(lgbmWeight));
                row.append($('<td>').text(catboostWeight));
                row.append($('<td>').html('<strong class="text-primary">' + totalReturn + '%</strong>'));
                row.append($('<td>').text(winRate + '%'));
                row.append($('<td>').text(annualReturn + '%'));
                row.append($('<td>').text(sharpeRatio));
                row.append($('<td>').text(mdd + '%'));
                
                const selectBtn = $('<button>')
                    .addClass('btn btn-sm btn-success')
                    .html('<i class="fas fa-check me-1"></i>선택')
                    .on('click', function() {
                        applyOptimizedWeights(weights, totalReturn);
                    });
                row.append($('<td>').append(selectBtn));
                
                tbody.append(row);
            });
        }
        
        // 결과 모달 표시
        $('#optimize_results_modal').modal('show');
    }
    
    function applyOptimizedWeights(weights, totalReturn) {
        const mlWeight = (weights.ml_pred_proba || 0).toFixed(1);
        const lgbmWeight = (weights.lgbm_pred_proba || 0).toFixed(1);
        const catboostWeight = (weights.catboost_pred_proba || 0).toFixed(1);
        
        const confirmMsg = `다음 가중치로 변경하시겠습니까?\n\n` +
            `ML: ${mlWeight}\n` +
            `LGBM: ${lgbmWeight}\n` +
            `CatBoost: ${catboostWeight}\n\n` +
            `예상 총수익률: ${totalReturn}%`;
        
        if (!confirm(confirmMsg)) {
            return;
        }
        
        // 가중치 저장
        $.ajax({
            url: '/api/weights',
            method: 'POST',
            contentType: 'application/json',
            data: JSON.stringify(weights),
            success: function(response) {
                if (response.success) {
                    showToast('가중치가 성공적으로 변경되었습니다.', 'success');
                    $('#optimize_results_modal').modal('hide');
                    // 페이지 새로고침하여 변경사항 반영
                    setTimeout(function() {
                        location.reload();
                    }, 1000);
                } else {
                    showToast('가중치 변경 실패: ' + (response.error || '알 수 없는 오류'), 'danger');
                }
            },
            error: function(xhr) {
                let errorMsg = '알 수 없는 오류';
                try {
                    const error = JSON.parse(xhr.responseText);
                    errorMsg = error.error || errorMsg;
                } catch (e) {
                    errorMsg = xhr.statusText || errorMsg;
                }
                showToast('가중치 변경 실패: ' + errorMsg, 'danger');
            }
        });
    }
    
    function handleBacktestComplete(data) {
        if (data.success) {
            showToast('백테스팅이 완료되었습니다.', 'success');
            setTimeout(function() {
                $('#backtest_modal').modal('hide');
                location.reload();
            }, 2000);
        } else {
            showToast('백테스팅 중 오류가 발생했습니다: ' + data.error, 'danger');
            setTimeout(function() {
                $('#backtest_modal').modal('hide');
                // 오류 발생 시 상태 복구
                resetBacktestState();
            }, 3000);
        }
    }
    
    function loadBacktestReport() {
        const container = $('#backtest_report');
        // 로딩 아이콘 표시
        container.html(`
            <div class="text-center py-5">
                <i class="fas fa-spinner fa-spin fa-3x text-primary mb-3"></i>
                <div class="h5 text-muted">백테스팅 리포트를 불러오는 중...</div>
                <div class="text-muted small">JSON 데이터를 분석하고 있습니다.</div>
            </div>
        `);
        
        // JSON 리포트 로드
        $.get('/api/backtest_report')
            .done(function(data) {
                renderBacktestReport(data);
            })
            .fail(function() {
                container.html('<div class="alert alert-danger">리포트를 로드할 수 없습니다.</div>');
            });
    }
    
    function renderBacktestReport(data) {
        const container = $('#backtest_report');
        container.empty();
        
        // 메타데이터 표시
        const metadata = data.metadata || {};
        const metrics = data.performance_metrics || {};
        const params = data.strategy_parameters || {};
        const rankFromLabel = params.rank_from != null ? params.rank_from : 1;
        const rankToLabel = params.rank_to != null ? params.rank_to : params.buy_universe_rank;
        const marcapMinLabel = (params.marcap_min_eok != null && Number(params.marcap_min_eok) > 0)
            ? `${Number(params.marcap_min_eok).toLocaleString()}억`
            : (params.rank_from != null || params.marcap_min_eok != null ? '제한 없음' : '-');
        const marcapMaxLabel = (params.marcap_max_eok != null && Number(params.marcap_max_eok) > 0)
            ? `${Number(params.marcap_max_eok).toLocaleString()}억`
            : (params.rank_from != null || params.marcap_min_eok != null ? '제한 없음' : '-');
        const cacheInfo = metadata.cache_info || {};
        
        // 캐시 정보 표시
        let cacheInfoHtml = '';
        if (cacheInfo.used) {
            const cacheCreatedAt = cacheInfo.created_at ? new Date(cacheInfo.created_at).toLocaleString('ko-KR') : '알 수 없음';
            cacheInfoHtml = `
                <div class="alert alert-info mb-3">
                    <i class="fas fa-info-circle me-2"></i>
                    <strong>캐시 파일 사용:</strong> ${cacheInfo.start_date} ~ ${cacheInfo.end_date}<br>
                    <small class="text-muted">캐시 생성일: ${cacheCreatedAt}</small>
                </div>
            `;
        }
        
        // 성과 지표 카드
        let metricsHtml = `
            <div class="row mb-4">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header">
                            <h5 class="mb-0"><i class="fas fa-chart-line me-2"></i>성과 지표</h5>
                        </div>
                        <div class="card-body">
                            <div class="row">
                                <div class="col-md-3 mb-3">
                                    <div class="text-center p-3 bg-light rounded">
                                        <div class="text-muted small mb-1">초기 자본</div>
                                        <div class="h5 mb-0">${formatCurrency(metrics.initial_capital)}</div>
                                    </div>
                                </div>
                                <div class="col-md-3 mb-3">
                                    <div class="text-center p-3 bg-light rounded">
                                        <div class="text-muted small mb-1">최종 자산</div>
                                        <div class="h5 mb-0 ${metrics.final_asset >= metrics.initial_capital ? 'text-danger' : 'text-primary'}">${formatCurrency(metrics.final_asset)}</div>
                                    </div>
                                </div>
                                <div class="col-md-3 mb-3">
                                    <div class="text-center p-3 bg-light rounded">
                                        <div class="text-muted small mb-1">총수익률</div>
                                        <div class="h5 mb-0 ${metrics.total_return >= 0 ? 'text-danger' : 'text-primary'}">${formatPercent(metrics.total_return)}</div>
                                    </div>
                                </div>
                                <div class="col-md-3 mb-3">
                                    <div class="text-center p-3 bg-light rounded">
                                        <div class="text-muted small mb-1">연환산 수익률</div>
                                        <div class="h5 mb-0 ${metrics.annual_return >= 0 ? 'text-danger' : 'text-primary'}">${formatPercent(metrics.annual_return)}</div>
                                    </div>
                                </div>
                                <div class="col-md-3 mb-3">
                                    <div class="text-center p-3 bg-light rounded">
                                        <div class="text-muted small mb-1">샤프 지수</div>
                                        <div class="h5 mb-0">${metrics.sharpe_ratio.toFixed(2)}</div>
                                    </div>
                                </div>
                                <div class="col-md-3 mb-3">
                                    <div class="text-center p-3 bg-light rounded">
                                        <div class="text-muted small mb-1">최대 낙폭 (MDD)</div>
                                        <div class="h5 mb-0 text-primary">${formatPercent(metrics.mdd)}</div>
                                    </div>
                                </div>
                                <div class="col-md-3 mb-3">
                                    <div class="text-center p-3 bg-light rounded">
                                        <div class="text-muted small mb-1">승률</div>
                                        <div class="h5 mb-0">${formatPercent(metrics.win_rate)}</div>
                                    </div>
                                </div>
                                <div class="col-md-3 mb-3">
                                    <div class="text-center p-3 bg-light rounded">
                                        <div class="text-muted small mb-1">테스트 기간</div>
                                        <div class="h6 mb-0">${metadata.test_period ? metadata.test_period.start_date + ' ~ ' + metadata.test_period.end_date : 'N/A'}</div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        `;
        
        // 전략 파라미터 카드
        let paramsHtml = `
            <div class="row mb-4">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header">
                            <h5 class="mb-0"><i class="fas fa-cogs me-2"></i>전략 파라미터</h5>
                        </div>
                        <div class="card-body">
                            <div class="row">
                                <div class="col-md-3 mb-2"><strong>거래 수수료:</strong> ${params.transaction_fee_rate.toFixed(3)}%</div>
                                <div class="col-md-3 mb-2"><strong>증권거래세:</strong> ${params.securities_transaction_tax_rate.toFixed(2)}%</div>
                                <div class="col-md-3 mb-2"><strong>최대 보유 기간:</strong> ${params.max_hold_period}일</div>
                                <div class="col-md-3 mb-2"><strong>익절 목표:</strong> ${params.take_profit_pct.toFixed(2)}%</div>
                                <div class="col-md-3 mb-2"><strong>손절 라인:</strong> ${params.stop_loss_pct.toFixed(2)}%</div>
                                <div class="col-md-3 mb-2"><strong>매수 종목 수:</strong> ${params.top_n}개</div>
                                <div class="col-md-3 mb-2"><strong>매수 대상:</strong> ${rankFromLabel}~${rankToLabel}위</div>
                                <div class="col-md-3 mb-2"><strong>시가총액:</strong> ${marcapMinLabel} ~ ${marcapMaxLabel}</div>
                                <div class="col-md-3 mb-2"><strong>BB&gt;1.2 리필제외:</strong> ${params.exclude_bb_gt_1_2 === false ? 'OFF' : 'ON'}</div>
                                <div class="col-md-3 mb-2"><strong>RF−LGBM갭&gt;0.22 리필제외:</strong> ${params.exclude_rf_lgbm_gap_gt_0_22 === false ? 'OFF' : 'ON'}</div>
                                <div class="col-md-3 mb-2"><strong>ATRr20≥11 리필제외:</strong> ${params.exclude_atr_ge_11 === false ? 'OFF' : 'ON'}</div>
                                <div class="col-md-3 mb-2"><strong>코스피약세∧기울기&lt;0.15 스킵:</strong> ${params.exclude_kospi_disp_lt_100 === true ? 'ON' : 'OFF'}</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        `;
        
        // 차트 영역
        let chartHtml = `
            <div class="row mb-4">
                <div class="col-12">
                    <div class="card">
                        <div class="card-header">
                            <h5 class="mb-0"><i class="fas fa-chart-area me-2"></i>포트폴리오 성과 차트</h5>
                        </div>
                        <div class="card-body">
                            <div id="backtest_chart" style="height: 500px;"></div>
                        </div>
                    </div>
                </div>
            </div>
        `;
        
        // 거래 로그 테이블
        let tradeLogHtml = '';
        if (data.trade_log && data.trade_log.length > 0) {
            tradeLogHtml = `
                <div class="row mb-4">
                    <div class="col-12">
                        <div class="card">
                            <div class="card-header">
                                <h5 class="mb-0"><i class="fas fa-list me-2"></i>상세 매매 기록</h5>
                            </div>
                            <div class="card-body">
                                <div class="table-responsive">
                                    <table id="backtest_trade_table" class="table table-striped table-hover">
                                        <thead class="table-dark">
                                            <tr>
                                                <th class="d-none">정렬순번</th>
                                                <th>거래일</th>
                                                <th>구분</th>
                                                <th>종목명</th>
                                                <th>종목코드</th>
                                                <th>매수일</th>
                                                <th>매도일</th>
                                                <th>보유기간</th>
                                                <th>매수가</th>
                                                <th>매도가</th>
                                                <th>수익률</th>
                                                <th>실현손익</th>
                                                <th>누적 실현손익</th>
                                                <th>매수금액</th>
                                                <th>시가총액</th>
                                                <th>RF 확률</th>
                                                <th>LGBM 확률</th>
                                                <th>CB 확률</th>
                                                <th>최종점수</th>
                                            </tr>
                                        </thead>
                                        <tbody>
            `;
            
            // 시가총액 포맷팅 함수
            function formatMarketCap(value) {
                if (value === null || value === undefined || isNaN(value)) return 'N/A';
                if (value >= 1000000000000) {
                    return (value / 1000000000000).toFixed(2) + '조';
                } else if (value >= 100000000) {
                    return (value / 100000000).toFixed(2) + '억';
                } else if (value >= 10000) {
                    return (value / 10000).toFixed(2) + '만';
                } else {
                    return formatCurrency(value);
                }
            }
            
            data.trade_log.forEach(function(trade) {
                const returnClass = trade.return !== null && trade.return !== undefined ? (trade.return >= 0 ? 'text-danger' : 'text-primary') : '';
                const profitClass = trade.profit !== null && trade.profit !== undefined ? (trade.profit >= 0 ? 'text-danger' : 'text-primary') : '';
                const cumulativeProfitClass = trade.cumulative_profit !== null && trade.cumulative_profit !== undefined ? (trade.cumulative_profit >= 0 ? 'text-danger' : 'text-primary') : '';
                
                tradeLogHtml += `
                    <tr class="trade-row" data-buy-date="${trade.buy_date || ''}" data-trade-date="${trade.trade_date || ''}" style="cursor: pointer;" title="클릭하여 매수일 순위 · 거래일 보유 확인">
                        <td class="d-none">${trade.trade_seq !== null && trade.trade_seq !== undefined ? trade.trade_seq : ''}</td>
                        <td>${trade.trade_date || 'N/A'}</td>
                        <td><span class="badge ${trade.type === 'buy' ? 'bg-primary' : 'bg-success'}">${trade.type === 'buy' ? '매수' : '매도'}</span></td>
                        <td>${trade.stock_name || 'N/A'}</td>
                        <td>${trade.ticker || 'N/A'}</td>
                        <td>${trade.buy_date || 'N/A'}</td>
                        <td>${trade.sell_date || 'N/A'}</td>
                        <td class="text-center">${trade.holding_period !== null && trade.holding_period !== undefined ? trade.holding_period + '일' : 'N/A'}</td>
                        <td class="text-end">${trade.buy_price !== null && trade.buy_price !== undefined ? formatCurrency(trade.buy_price) : 'N/A'}</td>
                        <td class="text-end">${trade.sell_price !== null && trade.sell_price !== undefined ? formatCurrency(trade.sell_price) : 'N/A'}</td>
                        <td class="text-end ${returnClass} fw-bold">${trade.return !== null && trade.return !== undefined ? formatPercent(trade.return) : 'N/A'}</td>
                        <td class="text-end text-nowrap ${profitClass} fw-bold">${trade.profit !== null && trade.profit !== undefined ? formatCurrency(trade.profit) : 'N/A'}</td>
                        <td class="text-end ${cumulativeProfitClass} fw-bold">${trade.cumulative_profit !== null && trade.cumulative_profit !== undefined ? formatCurrency(trade.cumulative_profit) : 'N/A'}</td>
                        <td class="text-end">${trade.buy_amount !== null && trade.buy_amount !== undefined ? formatCurrency(trade.buy_amount) : 'N/A'}</td>
                        <td class="text-end text-nowrap">${trade.buy_market_cap !== null && trade.buy_market_cap !== undefined ? formatMarketCap(trade.buy_market_cap) : 'N/A'}</td>
                        <td class="text-end">${trade.ml_pred_proba !== null && trade.ml_pred_proba !== undefined ? (trade.ml_pred_proba * 100).toFixed(2) + '%' : 'N/A'}</td>
                        <td class="text-end">${trade.lgbm_pred_proba !== null && trade.lgbm_pred_proba !== undefined ? (trade.lgbm_pred_proba * 100).toFixed(2) + '%' : '-'}</td>
                        <td class="text-end">${trade.catboost_pred_proba !== null && trade.catboost_pred_proba !== undefined ? (trade.catboost_pred_proba * 100).toFixed(2) + '%' : '-'}</td>
                        <td class="text-end">${trade.final_score !== null && trade.final_score !== undefined ? trade.final_score.toFixed(2) : 'N/A'}</td>
                    </tr>
                `;
            });
            
            tradeLogHtml += `
                                        </tbody>
                                    </table>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            `;
        }
        
        container.html(cacheInfoHtml + metricsHtml + paramsHtml + chartHtml + tradeLogHtml);
        
        // 차트 렌더링
        if (data.portfolio_history && data.portfolio_history.dates && data.portfolio_history.values) {
            renderBacktestChart(data);
        }
        
        // DataTables 초기화
        if ($('#backtest_trade_table').length) {
            if (!$.fn.DataTable.isDataTable('#backtest_trade_table')) {
                $('#backtest_trade_table').DataTable({
                    pageLength: 25,
                    order: [[1, 'desc'], [0, 'asc']], // 최신 거래일 + 동일일 순서 보존
                    language: {
                        "lengthMenu": "페이지당 _MENU_ 개씩 보기",
                        "zeroRecords": "데이터가 없습니다",
                        "info": "_START_ - _END_ / _TOTAL_ 개",
                        "infoEmpty": "0 개",
                        "infoFiltered": "(전체 _MAX_ 개 중 필터링됨)",
                        "search": "검색:",
                        "paginate": {
                            "first": "처음",
                            "last": "마지막",
                            "next": "다음",
                            "previous": "이전"
                        }
                    },
                    scrollX: true,
                    scrollCollapse: true,
                    responsive: false,
                    autoWidth: false,
                    columnDefs: [
                        { targets: 0, visible: false, searchable: false },
                        { width: "100px", targets: 1 },
                        { width: "80px", targets: 2 },
                        { width: "155px", targets: 3 },
                        { width: "100px", targets: 4 },
                        { width: "100px", targets: 5 },
                        { width: "100px", targets: 6 },
                        { width: "80px", targets: 7 },
                        { width: "100px", targets: 8 },
                        { width: "100px", targets: 9 },
                        { width: "100px", targets: 10 },
                        { width: "145px", targets: 11, className: 'text-nowrap' },
                        { width: "130px", targets: 12 },
                        { width: "120px", targets: 13 },
                        { width: "130px", targets: 14, className: 'text-nowrap' },
                        { width: "72px", targets: 15 },
                        { width: "78px", targets: 16 },
                        { width: "72px", targets: 17 },
                        { width: "90px", targets: 18 }
                    ]
                });
            }
        }
        
        // 일별 순위/보유 데이터 저장 (전역 변수)
        window.dailyRankingsData = data.daily_rankings || {};
        window.dailyHoldingsData = data.daily_holdings || {};
        
        // 거래 내역 행 클릭: 왼쪽=매수일 순위, 오른쪽=거래일 보유
        $(document).off('click.btTradeRow', '#backtest_trade_table tbody tr.trade-row');
        $(document).on('click.btTradeRow', '#backtest_trade_table tbody tr.trade-row', function() {
            const buyDate = $(this).data('buy-date');
            const tradeDate = $(this).data('trade-date') || buyDate;
            if ((!buyDate || buyDate === 'N/A') && (!tradeDate || tradeDate === 'N/A')) return;

            const rankingDate = (buyDate && buyDate !== 'N/A') ? buyDate : tradeDate;
            const holdingsDate = (tradeDate && tradeDate !== 'N/A') ? tradeDate : rankingDate;
            const rankings = window.dailyRankingsData[rankingDate] || [];
            const holdings = window.dailyHoldingsData[holdingsDate];
            const hasHoldingsKey = Object.prototype.hasOwnProperty.call(window.dailyHoldingsData, holdingsDate);

            $('#ranking_modal_date').text(rankingDate || '-');
            $('#holdings_modal_date').text(holdingsDate || '-');

            if (rankings.length > 0) {
                let rankingHtml = '';
                rankings.forEach(function(item) {
                    rankingHtml += `
                        <tr>
                            <td class="text-center">${item.rank}</td>
                            <td>
                                <div class="fw-semibold">${item.name || item.ticker}</div>
                                <div class="small text-muted">${item.ticker}</div>
                            </td>
                            <td class="text-end">${formatCurrency(item.close_price)}</td>
                            <td class="text-end">${item.score != null ? Number(item.score).toFixed(2) : '-'}</td>
                        </tr>
                    `;
                });
                $('#daily_ranking_table_body').html(rankingHtml);
            } else {
                $('#daily_ranking_table_body').html(`
                    <tr>
                        <td colspan="4" class="text-center py-4 text-muted">
                            해당 일자(${rankingDate})의 순위 데이터가 없습니다.
                        </td>
                    </tr>
                `);
            }

            if (!hasHoldingsKey) {
                $('#daily_holdings_table_body').html(`
                    <tr>
                        <td colspan="6" class="text-center py-4 text-muted">
                            보유 스냅샷이 없습니다. 백테스트를 다시 실행하면 표시됩니다.
                        </td>
                    </tr>
                `);
                $('#holdings_modal_note').text('');
            } else if (!holdings || holdings.length === 0) {
                $('#daily_holdings_table_body').html(`
                    <tr>
                        <td colspan="6" class="text-center py-4 text-muted">
                            ${holdingsDate} 장 마감 기준 보유 종목이 없습니다.
                        </td>
                    </tr>
                `);
                $('#holdings_modal_note').text('매도·매수 반영 후 잔고 기준입니다.');
            } else {
                let holdingsHtml = '';
                let pnlSum = 0;
                holdings.forEach(function(item) {
                    const ret = item.return;
                    const pnl = item.unrealized_pnl;
                    if (pnl != null && !isNaN(pnl)) pnlSum += Number(pnl);
                    const retClass = ret != null && !isNaN(ret) ? (ret >= 0 ? 'text-danger' : 'text-primary') : '';
                    const pnlClass = pnl != null && !isNaN(pnl) ? (pnl >= 0 ? 'text-danger' : 'text-primary') : '';
                    holdingsHtml += `
                        <tr>
                            <td>
                                <div class="fw-semibold">${item.name || item.ticker}</div>
                                <div class="small text-muted">${item.ticker}${item.buy_date ? ' · ' + item.buy_date + ' 매수' : ''}</div>
                            </td>
                            <td class="text-center">${item.holding_days != null ? item.holding_days + '일' : '-'}</td>
                            <td class="text-end">${item.buy_price != null ? formatCurrency(item.buy_price) : '-'}</td>
                            <td class="text-end">${item.close_price != null ? formatCurrency(item.close_price) : '-'}</td>
                            <td class="text-end ${retClass} fw-bold">${ret != null && !isNaN(ret) ? formatPercent(ret) : '-'}</td>
                            <td class="text-end ${pnlClass} fw-bold">${pnl != null && !isNaN(pnl) ? formatCurrency(pnl) : '-'}</td>
                        </tr>
                    `;
                });
                $('#daily_holdings_table_body').html(holdingsHtml);
                const pnlClass = pnlSum >= 0 ? 'text-danger' : 'text-primary';
                $('#holdings_modal_note').html(
                    `매도·매수 반영 후 장 마감 잔고 · 평가손익 합계 <span class="${pnlClass} fw-bold">${formatCurrency(pnlSum)}</span>`
                );
            }

            const modalElement = document.getElementById('daily_ranking_modal');
            const rankingModal = bootstrap.Modal.getInstance(modalElement) || new bootstrap.Modal(modalElement);
            rankingModal.show();
        });
    }
    
    function renderBacktestChart(data) {
        const portfolioDates = data.portfolio_history.dates || [];
        const portfolioValues = data.portfolio_history.values || [];
        const kospiDates = data.kospi_history.dates || [];
        const kospiValues = data.kospi_history.values || [];
        const tradeLog = data.trade_log || [];
        
        // 누적 실현손익 계산 (날짜별)
        const cumulativeProfitByDate = {};
        let cumulativeProfit = 0;
        
        // 거래 로그를 날짜순으로 정렬
        const sortedTrades = tradeLog.slice().sort(function(a, b) {
            const dateA = a.trade_date ? new Date(a.trade_date) : new Date(0);
            const dateB = b.trade_date ? new Date(b.trade_date) : new Date(0);
            return dateA - dateB;
        });
        
        // 매도 거래만 누적 실현손익 계산
        sortedTrades.forEach(function(trade) {
            if (trade.type === 'sell' && trade.profit !== null && trade.profit !== undefined) {
                cumulativeProfit += trade.profit;
                if (trade.trade_date) {
                    cumulativeProfitByDate[trade.trade_date] = cumulativeProfit;
                }
            }
        });
        
        // 포트폴리오 날짜에 대해 누적 실현손익 배열 생성
        const cumulativeProfitValues = [];
        let lastCumulativeProfit = 0;
        
        portfolioDates.forEach(function(date) {
            if (cumulativeProfitByDate[date] !== undefined) {
                lastCumulativeProfit = cumulativeProfitByDate[date];
            }
            cumulativeProfitValues.push(lastCumulativeProfit);
        });
        
        const traces = [];
        
        // 누적 실현손익 추적선 (억원 단위)
        if (portfolioDates.length > 0 && cumulativeProfitValues.length > 0) {
            const cumulativeProfitInHundredMillion = cumulativeProfitValues.map(function(val) {
                return val / 100000000; // 억원 단위로 변환
            });
            
            traces.push({
                x: portfolioDates,
                y: cumulativeProfitInHundredMillion,
                name: '누적 실현손익',
                type: 'scatter',
                mode: 'lines',
                line: { color: 'royalblue', width: 2 }
            });
        }
        
        // KOSPI 추적선 (초기 자본 기준 정규화된 값, 억원 단위)
        if (kospiDates.length > 0 && kospiValues.length > 0 && data.performance_metrics && data.performance_metrics.initial_capital) {
            const initialCapital = data.performance_metrics.initial_capital;
            const kospiInHundredMillion = kospiValues.map(function(val) {
                return (val - initialCapital) / 100000000; // 초기 자본 대비 변화를 억원 단위로
            });
            
            traces.push({
                x: kospiDates,
                y: kospiInHundredMillion,
                name: 'KOSPI (초기자본 대비)',
                type: 'scatter',
                mode: 'lines',
                line: { color: 'grey', width: 1, dash: 'dash' }
            });
        }
        
        // 날짜 포맷팅 함수 (월/일 형식)
        function formatDate(dateStr) {
            if (!dateStr) return '';
            const date = new Date(dateStr);
            if (isNaN(date.getTime())) return dateStr; // 유효하지 않은 날짜면 원본 반환
            const month = date.getMonth() + 1; // 0-11이므로 +1
            const day = date.getDate();
            return `${month}월 ${day}일`;
        }
        
        // X축 틱 값과 레이블 생성 (월/일 형식)
        const tickValues = [];
        const tickLabels = [];
        if (portfolioDates.length > 0) {
            const dateCount = portfolioDates.length;
            const tickInterval = Math.max(1, Math.floor(dateCount / 10)); // 최대 10개 틱
            
            for (let i = 0; i < dateCount; i += tickInterval) {
                const dateStr = portfolioDates[i];
                if (dateStr) {
                    const dateObj = new Date(dateStr);
                    if (!isNaN(dateObj.getTime())) {
                        tickValues.push(dateObj);
                        tickLabels.push(formatDate(dateStr));
                    }
                }
            }
            // 마지막 날짜도 포함
            if (dateCount > 0) {
                const lastDateStr = portfolioDates[dateCount - 1];
                const lastDateObj = new Date(lastDateStr);
                if (!isNaN(lastDateObj.getTime())) {
                    const lastTickValue = tickValues[tickValues.length - 1];
                    if (!lastTickValue || lastDateObj.getTime() !== lastTickValue.getTime()) {
                        tickValues.push(lastDateObj);
                        tickLabels.push(formatDate(lastDateStr));
                    }
                }
            }
        }
        
        // 호버 템플릿에 날짜 포맷 적용
        traces.forEach(function(trace) {
            if (trace.x && trace.x.length > 0) {
                trace.hovertemplate = '<b>%{customdata}</b><br>' +
                    trace.name + ': %{y:,.2f}억원<br>' +
                    '<extra></extra>';
                trace.customdata = trace.x.map(formatDate);
            }
        });
        
        const layout = {
            title: {
                text: '<b>포트폴리오 성과 비교 (누적 실현손익)</b>',
                font: { size: 16 }
            },
            xaxis: {
                title: '날짜',
                type: 'date',
                tickmode: tickValues.length > 0 ? 'array' : 'auto',
                tickvals: tickValues.length > 0 ? tickValues : undefined,
                ticktext: tickLabels.length > 0 ? tickLabels : undefined,
                tickformat: tickValues.length === 0 ? '%m/%d' : undefined, // fallback 형식
                tickangle: -45
            },
            yaxis: {
                title: '누적 실현손익 (억원)',
                tickformat: ',.2f'
            },
            hovermode: 'x unified',
            legend: {
                orientation: 'h',
                yanchor: 'bottom',
                y: 1.02,
                xanchor: 'right',
                x: 1
            },
            margin: { l: 100, r: 50, t: 60, b: 80 }  // 아래 여백 증가 (날짜 표시 공간)
        };
        
        Plotly.newPlot('backtest_chart', traces, layout, {
            responsive: true,
            displayModeBar: true
        });
    }
    
    function formatCurrency(value) {
        if (value === null || value === undefined || isNaN(value)) return 'N/A';
        return new Intl.NumberFormat('ko-KR', { style: 'currency', currency: 'KRW' }).format(value);
    }
    
    function formatPercent(value) {
        if (value === null || value === undefined || isNaN(value)) return 'N/A';
        const sign = value >= 0 ? '+' : '';
        return sign + (value * 100).toFixed(2) + '%';
    }
    
    function initializeFeatureChart() {
        // 피처 중요도 차트는 템플릿에서 직접 초기화됨
    }
    
    function initializeFeatureTable() {
        // DataTables 재초기화 방지
        if (!$.fn.DataTable.isDataTable('#feature_table')) {
            $('#feature_table').DataTable({
                pageLength: 25,
                order: [[1, 'desc']],
                language: {
                    "lengthMenu": "페이지당 _MENU_ 개씩 보기",
                    "zeroRecords": "데이터가 없습니다",
                    "info": "_START_ - _END_ / _TOTAL_ 개",
                    "infoEmpty": "0 개",
                    "infoFiltered": "(전체 _MAX_ 개 중 필터링됨)",
                    "search": "검색:",
                    "paginate": {
                        "first": "처음",
                        "last": "마지막",
                        "next": "다음",
                        "previous": "이전"
                    }
                }
            });
        }
    }
    
    function validateForm(form) {
        let isValid = true;
        
        form.find('input[required]').each(function() {
            if (!$(this).val()) {
                $(this).addClass('is-invalid');
                isValid = false;
            } else {
                $(this).removeClass('is-invalid');
            }
        });
        
        return isValid;
    }
    
    function formatNumberInput(input) {
        const value = parseFloat(input.val());
        if (!isNaN(value)) {
            if (input.attr('step') === '0.001') {
                input.val(value.toFixed(3));
            } else if (input.attr('step') === '0.1') {
                input.val(value.toFixed(1));
            } else {
                input.val(Math.round(value));
            }
        }
    }
    
    function showToast(message, type = 'info') {
        const toastId = 'toast-' + Date.now();
        const toastHtml = `
            <div id="${toastId}" class="toast align-items-center text-white bg-${type} border-0" role="alert" aria-live="assertive" aria-atomic="true">
                <div class="d-flex">
                    <div class="toast-body">
                        ${message}
                    </div>
                    <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
                </div>
            </div>
        `;
        
        // 토스트 컨테이너가 없으면 생성
        if (!$('#toast-container').length) {
            $('body').append('<div id="toast-container" class="toast-container position-fixed top-0 end-0 p-3"></div>');
        }
        
        $('#toast-container').append(toastHtml);
        
        const toastElement = document.getElementById(toastId);
        const toast = new bootstrap.Toast(toastElement, {
            autohide: true,
            delay: 5000
        });
        toast.show();
    }
    
    // 전역 함수로 노출
    window.showStockDetails = showStockDetails;
    window.showToast = showToast;
    window.loadBacktestReport = loadBacktestReport;

    // ==============================
    // 가중치 수정 모달 (공용)
    // ==============================

    let weightsModalInstance = null;

    function openWeightsModal() {
        const modalEl = document.getElementById('weights_modal');
        if (!modalEl) {
            showToast('가중치 모달을 찾을 수 없습니다.', 'warning');
            return;
        }

        if (!weightsModalInstance) {
            weightsModalInstance = new bootstrap.Modal(modalEl);
        }

        // UI 초기화
        hideWeightsAlert();
        $('#weights_tbody').empty();
        $('#weights_sum').text('0');
        $('#weights_file_path').text('-');
        $('#weights_file_exists_badge').removeClass('bg-success bg-danger bg-secondary').addClass('bg-secondary').text('확인중');

        // 로드 후 표시
        loadWeightsIntoModal().then(function() {
            weightsModalInstance.show();
        }).catch(function(err) {
            showWeightsAlert(err?.message || '가중치 로딩 실패');
            weightsModalInstance.show();
        });
    }

    function showWeightsAlert(message) {
        $('#weights_modal_alert').removeClass('d-none').text(message);
    }

    function hideWeightsAlert() {
        $('#weights_modal_alert').addClass('d-none').text('');
    }

    function computeWeightsSum() {
        let sum = 0;
        $('#weights_tbody tr').each(function() {
            const val = parseFloat($(this).find('.weight-value').val());
            if (!isNaN(val)) sum += val;
        });
        $('#weights_sum').text(sum.toFixed(6));
    }

    function addWeightsRow(key = '', value = 0) {
        const displayNameMap = {
            'ml_pred_proba': 'ml_pred_proba (RF 상승확률)',
            'lgbm_pred_proba': 'lgbm_pred_proba (LGBM 상승확률)',
            'catboost_pred_proba': 'catboost_pred_proba (CatBoost 상승확률)'
        };
        const displayName = displayNameMap[key] || key;
        const rowHtml = `
            <tr data-key="${escapeHtml(key)}">
                <td>
                    <div class="fw-semibold">${escapeHtml(displayName)}</div>
                    <div class="text-muted small">${escapeHtml(key)}</div>
                </td>
                <td>
                    <input type="range" class="form-range weight-slider mb-1" min="0" max="1" step="0.01" value="${value}">
                    <div class="input-group input-group-sm">
                        <input type="number" class="form-control form-control-sm weight-value text-end" step="0.000001" min="0" value="${value}">
                        <span class="input-group-text">%</span>
                    </div>
                </td>
            </tr>
        `;
        $('#weights_tbody').append(rowHtml);
        computeWeightsSum();
    }

    $(document).on('input', '.weight-slider', function() {
        const val = $(this).val();
        $(this).closest('td').find('.weight-value').val(val);
        computeWeightsSum();
    });

    $(document).on('input', '.weight-value', function() {
        const val = $(this).val();
        $(this).closest('td').find('.weight-slider').val(val);
        computeWeightsSum();
    });

    function escapeHtml(str) {
        if (str === null || str === undefined) return '';
        return String(str)
            .replaceAll('&', '&amp;')
            .replaceAll('<', '&lt;')
            .replaceAll('>', '&gt;')
            .replaceAll('"', '&quot;')
            .replaceAll("'", '&#039;');
    }

    function loadWeightsIntoModal() {
        return $.get('/api/weights').then(function(data) {
            if (!data || !data.weights) throw new Error('가중치 응답이 올바르지 않습니다.');

            $('#weights_file_path').text(data.file_path || '-');
            if (data.file_exists) {
                $('#weights_file_exists_badge').removeClass('bg-secondary bg-danger').addClass('bg-success').text('존재');
            } else {
                $('#weights_file_exists_badge').removeClass('bg-secondary bg-success').addClass('bg-danger').text('없음');
            }

            const weights = data.weights || {};
            const allowedKeys = (data.allowed_keys || Object.keys(weights)).slice();
            // 서버에서 준 allowed_keys 순서를 우선 사용
            const keys = allowedKeys.length ? allowedKeys : Object.keys(weights).sort();
            $('#weights_tbody').empty();
            keys.forEach(function(k) {
                addWeightsRow(k, weights[k]);
            });
        });
    }

    function collectWeightsFromModal() {
        const weights = {};
        $('#weights_tbody tr').each(function() {
            const k = String($(this).attr('data-key') || '').trim();
            const vRaw = $(this).find('.weight-value').val();
            const v = parseFloat(vRaw);
            if (!k) return;
            weights[k] = isNaN(v) ? 0 : v;
        });
        return weights;
    }

    $(document).on('input', '.weight-value', function() {
        computeWeightsSum();
    });

    $(document).on('click', '#weights_save_btn', function() {
        hideWeightsAlert();

        const weights = collectWeightsFromModal();
        const normalize = $('#weights_normalize_toggle').is(':checked');

        if (Object.keys(weights).length === 0) {
            showWeightsAlert('저장할 가중치가 없습니다. (키를 입력하세요)');
            return;
        }

        // 저장 버튼 비활성화
        $('#weights_save_btn').prop('disabled', true).text('저장 중...');

        $.ajax({
            url: '/api/weights',
            method: 'POST',
            contentType: 'application/json',
            data: JSON.stringify({ weights: weights, normalize: normalize }),
            success: function(resp) {
                if (resp && resp.success) {
                    showToast('가중치가 저장되었습니다. (다음 분석/백테스트부터 반영)', 'success');
                    // 다시 로드해서 정규화 결과 반영
                    loadWeightsIntoModal().catch(function() {});
                } else {
                    showWeightsAlert(resp?.error || '저장 실패');
                }
            },
            error: function(xhr) {
                let msg = '저장 실패';
                try {
                    const j = JSON.parse(xhr.responseText);
                    msg = j.error || j.message || msg;
                } catch (e) {}
                showWeightsAlert(msg);
            },
            complete: function() {
                $('#weights_save_btn').prop('disabled', false).html('<i class="fas fa-save me-1"></i>저장');
            }
        });
    });

    // 전역으로도 노출 (디버그/재사용)
    window.openWeightsModal = openWeightsModal;
});
